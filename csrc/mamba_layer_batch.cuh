/*
 * One launch for one Mamba layer across a batch of host slots.
 *
 * The host slot stays one contiguous snapshot.  Inside the per-rank slice the
 * layer's members are one contiguous span.  Slot ids are read from pinned
 * host memory (they are not memcpy'd onto the data copy stream).  The small
 * member table is staged on a side stream when index_off_copy_stream is set.
 */
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace flexkv {

struct MambaBatchMember {
  int64_t offset_in_layer = 0;
  int64_t nbytes = 0;
  uint64_t gpu_base = 0;
  int64_t gpu_block_stride = 0;
};

struct MambaBatchArgs {
  const int64_t *cpu_slot_ids = nullptr; // pinned host
  const int64_t *gpu_slot_ids = nullptr; // pinned host
  int num_slots = 0;
  char *host_base = nullptr;
  int64_t host_layer_offset = 0;
  int64_t slot_stride = 0;
  int64_t rank_byte_offset = 0;
  bool is_host_to_device = false;
  bool index_off_copy_stream = false;
  int transfer_num_cta = 4;
  std::vector<MambaBatchMember> members;
};

void launch_mamba_layer_batch(const MambaBatchArgs &args, cudaStream_t stream);

} // namespace flexkv
