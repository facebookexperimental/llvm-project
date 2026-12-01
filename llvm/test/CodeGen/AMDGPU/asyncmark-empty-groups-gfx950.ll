; RUN: llc -global-isel=0 -mtriple=amdgcn -mcpu=gfx950 -verify-machineinstrs < %s | FileCheck %s
; RUN: llc -global-isel=1 -mtriple=amdgcn -mcpu=gfx950 -verify-machineinstrs < %s | FileCheck %s

; CHECK-LABEL: empty_async_groups:
; CHECK: global_load_lds_dwordx4
; CHECK: ; asyncmark
; CHECK: ; asyncmark
; CHECK: ; asyncmark
; CHECK: ; wait_asyncmark(0)
; CHECK-NEXT: s_waitcnt vmcnt(0)
; CHECK: ds_read_b128

define void @empty_async_groups(ptr addrspace(1) %src, ptr addrspace(3) %lds, ptr addrspace(1) %out) {
  call void @llvm.amdgcn.global.load.async.lds(ptr addrspace(1) %src, ptr addrspace(3) %lds, i32 16, i32 0, i32 0)
  call void @llvm.amdgcn.asyncmark()
  call void @llvm.amdgcn.asyncmark()
  call void @llvm.amdgcn.asyncmark()
  call void @llvm.amdgcn.wait.asyncmark(i16 0)
  %value = load <4 x i32>, ptr addrspace(3) %lds, align 16
  store <4 x i32> %value, ptr addrspace(1) %out, align 16
  ret void
}

; CHECK-LABEL: empty_group_wait_one:
; CHECK: global_load_lds_dwordx4
; CHECK: ; asyncmark
; CHECK: ; asyncmark
; CHECK: global_load_lds_dwordx4
; CHECK: ; asyncmark
; CHECK: ; wait_asyncmark(1)
; CHECK-NEXT: s_waitcnt vmcnt(1)
; CHECK: ds_read_b128

define void @empty_group_wait_one(ptr addrspace(1) %src, ptr addrspace(3) %lds, ptr addrspace(1) %out) {
  call void @llvm.amdgcn.global.load.async.lds(ptr addrspace(1) %src, ptr addrspace(3) %lds, i32 16, i32 0, i32 0)
  call void @llvm.amdgcn.asyncmark()
  call void @llvm.amdgcn.asyncmark()
  %next_src = getelementptr i8, ptr addrspace(1) %src, i32 16
  %next_lds = getelementptr i8, ptr addrspace(3) %lds, i32 1024
  call void @llvm.amdgcn.global.load.async.lds(ptr addrspace(1) %next_src, ptr addrspace(3) %next_lds, i32 16, i32 0, i32 0)
  call void @llvm.amdgcn.asyncmark()
  call void @llvm.amdgcn.wait.asyncmark(i16 1)
  %value = load <4 x i32>, ptr addrspace(3) %lds, align 16
  store <4 x i32> %value, ptr addrspace(1) %out, align 16
  ret void
}

declare void @llvm.amdgcn.global.load.async.lds(ptr addrspace(1), ptr addrspace(3), i32, i32, i32)
declare void @llvm.amdgcn.asyncmark()
declare void @llvm.amdgcn.wait.asyncmark(i16)
