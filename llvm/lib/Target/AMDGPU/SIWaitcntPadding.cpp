//===- SIWaitcntPadding.cpp - Balance waitcnts across branches -----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Pad the opposite edge of conditional branches guarding memory operations
// annotated with amdgpu.balance_waits, before waitcnt insertion analysis.
//
//===----------------------------------------------------------------------===//

#include "SIWaitcntPadding.h"
#include "AMDGPUWaitcntUtils.h"
#include "GCNSubtarget.h"
#include "SIInstrInfo.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/CodeGen/MachineDomTreeUpdater.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/MachineLoopInfo.h"
#include "llvm/CodeGen/MachinePostDominators.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"
#include <optional>

using namespace llvm;

#define DEBUG_TYPE "si-insert-waitcnts"

static cl::opt<bool> BalanceWaitsRequirePending(
    "amdgpu-balance-waits-require-pending",
    cl::desc("Only pad an arm if an older VM counter event may be in flight at "
             "the branch and is waited on after the join, so that the padding "
             "can relax a wait"),
    cl::init(true), cl::Hidden);

namespace {

/// May-be-pending VM counter events at a program point, before waitcnt
/// insertion: the register units written by loads whose results have not been
/// read yet (any read forces a wait for that load).
struct PendingState {
  SmallSetVector<unsigned, 16> Units;
  /// Events without a destination (stores, BUFFER_INV) do not end when a
  /// register is read, so only count them.
  bool Unregistered = false;

  bool any() const { return !Units.empty() || Unregistered; }

  bool merge(const PendingState &O) {
    bool Changed = false;
    for (unsigned U : O.Units)
      Changed |= Units.insert(U);
    if (O.Unregistered && !Unregistered)
      Unregistered = Changed = true;
    return Changed;
  }
};

/// Forward may-analysis of pending VM counter events, used to decide whether
/// padding an arm can relax any wait.
class PendingEvents {
  const SIRegisterInfo &TRI;
  const AMDGPU::IsaVersion IV;
  DenseMap<const MachineBasicBlock *, PendingState> Out;

public:
  PendingEvents(MachineFunction &MF)
      : TRI(*MF.getSubtarget<GCNSubtarget>().getRegisterInfo()),
        IV(AMDGPU::getIsaVersion(MF.getSubtarget<GCNSubtarget>().getCPU())) {
    ReversePostOrderTraversal<MachineFunction *> RPOT(&MF);
    bool Changed = true;
    while (Changed) {
      Changed = false;
      for (MachineBasicBlock *MBB : RPOT) {
        PendingState S = in(*MBB);
        for (const MachineInstr &MI : *MBB)
          transfer(S, MI);
        Changed |= Out[MBB].merge(S);
      }
    }
  }

  PendingState in(const MachineBasicBlock &MBB) const {
    PendingState S;
    for (const MachineBasicBlock *P : MBB.predecessors())
      if (auto It = Out.find(P); It != Out.end())
        S.merge(It->second);
    return S;
  }

  /// Does \p MI read a register unit of \p Units?
  bool reads(const MachineInstr &MI,
             const SmallSetVector<unsigned, 16> &Units) const {
    if (Units.empty())
      return false;
    for (const MachineOperand &MO : MI.all_uses())
      if (MO.getReg().isPhysical())
        for (MCRegUnit U : TRI.regunits(MO.getReg().asMCReg()))
          if (Units.count(static_cast<unsigned>(U)))
            return true;
    return false;
  }

  void transfer(PendingState &S, const MachineInstr &MI) const {
    unsigned Opc = MI.getOpcode();
    if (Opc == AMDGPU::S_WAITCNT || Opc == AMDGPU::S_WAITCNT_soft) {
      AMDGPU::Waitcnt W = AMDGPU::decodeWaitcnt(IV, MI.getOperand(0).getImm());
      if (W.get(AMDGPU::LOAD_CNT) == 0)
        S = PendingState();
      return;
    }
    if (MI.isCall() || MI.isReturn()) {
      S = PendingState();
      return;
    }
    // A read of a pending result waits for it. In-order completion also
    // completes older events, but which events are older is not tracked, so
    // stay conservative and only retire the read event.
    if (reads(MI, S.Units))
      for (const MachineOperand &MO : MI.all_uses())
        if (MO.getReg().isPhysical())
          for (MCRegUnit U : TRI.regunits(MO.getReg().asMCReg()))
            S.Units.remove(static_cast<unsigned>(U));

    if (!SIInstrInfo::usesVM_CNT(MI))
      return;
    bool HasDef = false;
    for (const MachineOperand &MO : MI.all_defs())
      if (MO.getReg().isPhysical()) {
        HasDef = true;
        for (MCRegUnit U : TRI.regunits(MO.getReg().asMCReg()))
          S.Units.insert(static_cast<unsigned>(U));
      }
    if (!HasDef)
      S.Unregistered = true;
  }

  /// Padding the edges bypassing \p Arm can only relax a wait if an event
  /// older than the arm's may be in flight when the branch is taken. If the
  /// join's first read of any pending result also reads a result of the arm,
  /// that wait covers all older events anyway.
  bool mayRelaxWait(const MachineBasicBlock &Arm) const {
    for (const MachineBasicBlock *Branch : Arm.predecessors()) {
      auto It = Out.find(Branch);
      if (It == Out.end() || !It->second.any())
        return false;
    }

    const MachineBasicBlock *Join = Arm.getSingleSuccessor();
    if (!Join)
      return true;

    // Results written in the arm, and results pending from before the branch.
    PendingState ArmState;
    for (const MachineInstr &MI : Arm)
      transfer(ArmState, MI);
    PendingState Older = in(Arm);
    for (const MachineInstr &MI : *Join) {
      // A read of an arm result waits for the youngest events, which covers
      // the older ones, too, whether or not the arm was taken.
      if (reads(MI, ArmState.Units))
        return false;
      if (reads(MI, Older.Units))
        return true;
    }
    return true;
  }
};

[[maybe_unused]] void printIgnored(const MachineBasicBlock &Arm,
                                   StringRef Reason) {
  dbgs() << "Ignoring amdgpu-balance-waits in " << printMBBReference(Arm)
         << " of " << Arm.getParent()->getName() << ": " << Reason << '\n';
}

/// An edge that bypasses an annotated arm and needs padding.
struct PaddingEdge {
  /// The branch block.
  MachineBasicBlock *From;
  /// The block that From branches to instead of the arm.
  MachineBasicBlock *To;
  /// Pad inside To (before its terminators) instead of splitting From->To.
  bool PadInTo;
};

using PaddingEdges = SmallVector<PaddingEdge, 2>;

/// Return the edges bypassing \p Arm that must be padded to balance the counter
/// events of \p Arm, or std::nullopt if the CFG around \p Arm is unsupported.
std::optional<PaddingEdges> getCounterPaddingEdges(MachineBasicBlock &Arm,
                                                   MachineLoopInfo &MLI) {
  auto Reject = [&Arm](StringRef Reason) -> std::optional<PaddingEdges> {
    LLVM_DEBUG(printIgnored(Arm, Reason));
    return std::nullopt;
  };

  // Each predecessor of the arm must be a two-way branch that either skips
  // the arm and continues at the arm's single successor (a triangle):
  //
  //     Branch
  //      |   \
  //      |    Arm
  //      |   /
  //     Join
  //
  // or branches to a block with a single predecessor and the same successors
  // as the arm (a diamond):
  //
  //      Branch
  //      /   \
  //  Other    Arm
  //      \   /
  //       Join
  //
  // The arm may branch to several successors in the diamond case. This happens
  // when tail duplication copies the join into the arm, leaving Other as the
  // only predecessor of the original join. The arm may also have several such
  // predecessors when tail duplication copies the branch block. All bypassing
  // edges are then padded.
  if (Arm.isEHPad())
    return Reject("arm is an EH pad");
  if (Arm.pred_empty() || Arm.succ_empty())
    return Reject("arm lacks a predecessor or successor");
  SmallPtrSet<const MachineBasicBlock *, 4> Succs(llvm::from_range,
                                                  Arm.successors());
  if (Succs.size() != Arm.succ_size())
    return Reject("arm has duplicate successors");
  MachineBasicBlock *Join = Arm.getSingleSuccessor();

  auto HasArmSuccessors = [&](const MachineBasicBlock &MBB) {
    return MBB.succ_size() == Succs.size() &&
           all_of(MBB.successors(),
                  [&](const MachineBasicBlock *S) { return Succs.count(S); });
  };

  PaddingEdges Edges;
  SmallPtrSet<const MachineBasicBlock *, 4> Bypasses;
  for (MachineBasicBlock *Branch : Arm.predecessors()) {
    if (Branch == &Arm)
      return Reject("arm is a self-loop");
    if (Branch->succ_size() != 2)
      return Reject("branch does not have exactly two successors");
    MachineBasicBlock *Other = *Branch->succ_begin() != &Arm
                                   ? *Branch->succ_begin()
                                   : *std::next(Branch->succ_begin());
    if (Other == &Arm)
      return Reject("branch does not bypass the arm");
    if (Other->isEHPad())
      return Reject("bypassing block is an EH pad");

    if (Other == Join) {
      // Triangle: the edge Branch->Join must be split to hold the padding.
      if (!Branch->canSplitCriticalEdge(Join, &MLI))
        return Reject("branch-to-join edge cannot be split");
      Edges.push_back({Branch, Join, /*PadInTo=*/false});
      Bypasses.insert(Branch);
    } else if (Other->getSinglePredecessor() == Branch &&
               HasArmSuccessors(*Other)) {
      // Diamond: pad Other.
      Edges.push_back({Branch, Other, /*PadInTo=*/true});
      Bypasses.insert(Other);
    } else {
      return Reject("not a triangle or diamond");
    }
  }

  // With a single join, only the balanced paths may reach it, so that the
  // padding is not wasted on a join that other paths enter unbalanced anyway.
  if (Join && any_of(Join->predecessors(), [&](const MachineBasicBlock *P) {
        return P != &Arm && !Bypasses.count(P);
      }))
    return Reject("join has predecessors outside the triangle or diamond");
  return Edges;
}

} // end anonymous namespace

AMDGPU::CounterPaddingResult AMDGPU::expandCounterPaddingHints(
    MachineFunction &MF, MachineLoopInfo &MLI, MachineDominatorTree *MDT,
    MachinePostDominatorTree &PDT, const HardwareLimits &Limits) {
  const GCNSubtarget &ST = MF.getSubtarget<GCNSubtarget>();
  const SIInstrInfo &TII = *ST.getInstrInfo();

  // In future this should encode the padding instruction, too, but for now
  // we only support `buffer_inv 0`.
  struct PaddingRequest {
    bool PadInTo;
    unsigned Count;
    DebugLoc DL;
  };
  // Keyed by the padded edge (From, To).
  MapVector<std::pair<MachineBasicBlock *, MachineBasicBlock *>, PaddingRequest>
      Requests;
  CounterPaddingResult Result;
  std::optional<PendingEvents> Pending;
  for (MachineBasicBlock &MBB : MF) {
    // The edges to pad only depend on the arm, so look them up lazily, once.
    std::optional<std::optional<PaddingEdges>> Edges;
    std::optional<bool> MayRelax;
    for (const MachineInstr &MI : MBB.instrs()) {
      if (!any_of(MI.memoperands(), [](const MachineMemOperand *MMO) {
            return MMO->getFlags() & MOBalanceWaits;
          }))
        continue;
      // Each annotated instruction accounts for one padding event, so that the
      // padding follows however many instructions the access was lowered to.
      // For now only LOAD/VM counter events are balanced.
      if (!SIInstrInfo::usesVM_CNT(MI)) {
        LLVM_DEBUG(printIgnored(MBB, "access does not use the VM counter"));
        continue;
      }
      if (!Edges)
        Edges = getCounterPaddingEdges(MBB, MLI);
      if (!*Edges)
        continue;
      if (BalanceWaitsRequirePending) {
        if (!MayRelax) {
          if (!Pending)
            Pending.emplace(MF);
          MayRelax = Pending->mayRelaxWait(MBB);
          if (!*MayRelax)
            LLVM_DEBUG(printIgnored(MBB, "padding cannot relax a wait"));
        }
        if (!*MayRelax)
          continue;
      }
      for (const PaddingEdge &E : **Edges) {
        auto [It, Inserted] = Requests.try_emplace(
            {E.From, E.To}, PaddingRequest{E.PadInTo, 1, MI.getDebugLoc()});
        if (!Inserted)
          ++It->second.Count;
      }
    }
  }

  MachineDomTreeUpdater MDTU(MDT, &PDT,
                             MachineDomTreeUpdater::UpdateStrategy::Eager);
  for (const auto &[Edge, R] : Requests) {
    auto [Branch, To] = Edge;
    MachineBasicBlock *PadBlock = To;
    if (!R.PadInTo) {
      MachineBasicBlock *PrevFallthrough = Branch->getNextNode();
      MachineBasicBlock::SplitCriticalEdgeAnalyses Analyses{};
      Analyses.MLI = &MLI;
      PadBlock = Branch->SplitCriticalEdge(To, Analyses,
                                           /*LiveInSets=*/nullptr, &MDTU);
      if (!PadBlock) {
        LLVM_DEBUG(
            printIgnored(*Branch, "failed to split branch-to-join edge"));
        continue;
      }
      // SplitCriticalEdge places the new block right after Branch. If the arm
      // was Branch's fallthrough, that turns the arm's path into a taken
      // branch (e.g. s_cbranch_execz becomes s_cbranch_execnz + s_branch), so
      // move the padding out of line instead and only make the bypassing path
      // jump. If the join was the fallthrough, the padding block simply falls
      // through to it and neither path gains a branch.
      if (PrevFallthrough != To && PadBlock != &MF.back()) {
        MachineBasicBlock *PadFallthrough = PadBlock->getNextNode();
        PadBlock->moveAfter(&MF.back());
        Branch->updateTerminator(PadBlock);
        PadBlock->updateTerminator(PadFallthrough);
      }
      Result.ChangedCFG = true;
    }
    // Padding beyond the counter's wait range can't relax any further waits.
    unsigned Count = std::min(R.Count, Limits.LoadcntMax - 1);
    if (Count != R.Count)
      LLVM_DEBUG(dbgs() << "Clamping padding of "
                        << printMBBReference(*PadBlock) << " from " << R.Count
                        << " to " << Count << '\n');
    auto InsertPt = PadBlock->getFirstTerminator();
    for (unsigned I = 0; I != Count; ++I)
      BuildMI(*PadBlock, InsertPt, R.DL, TII.get(AMDGPU::BUFFER_INV)).addImm(0);
    Result.Changed = true;
    LLVM_DEBUG(dbgs() << "Padded " << printMBBReference(*PadBlock) << " with "
                      << Count << " BUFFER_INV for amdgpu-balance-waits in "
                      << MF.getName() << '\n');
  }
  return Result;
}
