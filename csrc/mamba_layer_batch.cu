#include "mamba_layer_batch.cuh"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace flexkv {

namespace {

// Device-side copy of one member.  gpu_base is the slot-0 address of that
// member's local layer on this rank.
struct MemberDev {
  int64_t offset_in_layer;
  int64_t nbytes;
  uint64_t gpu_base;
  int64_t gpu_block_stride;
};

constexpr int kMetaRing = 4;

struct MetaSlot {
  void *buf = nullptr;
  size_t cap = 0;
  cudaEvent_t consumed = nullptr;
};

struct MetaRing {
  MetaSlot slots[kMetaRing];
  int cursor = 0;
  cudaStream_t index_stream = nullptr;
  std::vector<cudaEvent_t> retire;
};

MetaRing &meta_ring() {
  thread_local MetaRing ring;
  return ring;
}

void reap_events(MetaRing &ring) {
  auto it = ring.retire.begin();
  while (it != ring.retire.end()) {
    const cudaError_t q = cudaEventQuery(*it);
    if (q == cudaSuccess) {
      cudaEventDestroy(*it);
      it = ring.retire.erase(it);
    } else if (q == cudaErrorNotReady) {
      ++it;
    } else {
      cudaGetLastError();
      ++it;
    }
  }
}

cudaStream_t index_stream_of(MetaRing &ring) {
  if (ring.index_stream == nullptr) {
    const cudaError_t err =
        cudaStreamCreateWithFlags(&ring.index_stream, cudaStreamNonBlocking);
    if (err != cudaSuccess) {
      throw std::runtime_error(std::string("mamba index stream: ") +
                               cudaGetErrorString(err));
    }
  }
  return ring.index_stream;
}

struct Staged {
  void *ptr = nullptr;
  int slot = 0;
};

// Stage the member table.  Slot ids themselves stay in pinned host memory.
// When `off_copy_stream` is set, this H2D runs on the index stream and the
// data stream only waits; a later reuse of the same ring slot waits until the
// kernel that consumed it has been recorded.
Staged stage_member_table(const void *src, size_t bytes, cudaStream_t data,
                          bool off_copy_stream) {
  MetaRing &ring = meta_ring();
  reap_events(ring);
  const int slot = ring.cursor % kMetaRing;
  ring.cursor++;
  MetaSlot &s = ring.slots[slot];
  cudaStream_t writer = data;
  if (off_copy_stream) {
    writer = index_stream_of(ring);
  }
  if (s.consumed != nullptr) {
    const cudaError_t wait =
        cudaStreamWaitEvent(writer, s.consumed, 0);
    if (wait != cudaSuccess) {
      throw std::runtime_error(std::string("mamba member-table wait: ") +
                               cudaGetErrorString(wait));
    }
    ring.retire.push_back(s.consumed);
    s.consumed = nullptr;
  }
  if (s.cap < bytes) {
    if (s.buf != nullptr) {
      // The wait above is queued, not finished.  Sync the writer before
      // freeing a buffer a previous kernel might still be reading.
      const cudaError_t sync = cudaStreamSynchronize(writer);
      if (sync != cudaSuccess) {
        throw std::runtime_error(std::string("mamba member-table grow: ") +
                                 cudaGetErrorString(sync));
      }
      cudaFree(s.buf);
      s.buf = nullptr;
      s.cap = 0;
    }
    const cudaError_t alloc = cudaMalloc(&s.buf, bytes);
    if (alloc != cudaSuccess) {
      throw std::runtime_error(std::string("mamba member-table alloc: ") +
                               cudaGetErrorString(alloc));
    }
    s.cap = bytes;
  }
  const cudaError_t copy =
      cudaMemcpyAsync(s.buf, src, bytes, cudaMemcpyHostToDevice, writer);
  if (copy != cudaSuccess) {
    throw std::runtime_error(std::string("mamba member-table copy: ") +
                             cudaGetErrorString(copy));
  }
  if (off_copy_stream) {
    cudaEvent_t ready = nullptr;
    const cudaError_t created =
        cudaEventCreateWithFlags(&ready, cudaEventDisableTiming);
    if (created != cudaSuccess) {
      throw std::runtime_error(std::string("mamba member-table event: ") +
                               cudaGetErrorString(created));
    }
    cudaEventRecord(ready, writer);
    cudaStreamWaitEvent(data, ready, 0);
    ring.retire.push_back(ready);
  }
  return Staged{s.buf, slot};
}

void release_member_table(int slot, cudaStream_t data) {
  MetaRing &ring = meta_ring();
  MetaSlot &s = ring.slots[slot];
  cudaEvent_t done = nullptr;
  const cudaError_t created =
      cudaEventCreateWithFlags(&done, cudaEventDisableTiming);
  if (created != cudaSuccess) {
    throw std::runtime_error(std::string("mamba member-table done event: ") +
                             cudaGetErrorString(created));
  }
  const cudaError_t recorded = cudaEventRecord(done, data);
  if (recorded != cudaSuccess) {
    cudaEventDestroy(done);
    throw std::runtime_error(std::string("mamba member-table record: ") +
                             cudaGetErrorString(recorded));
  }
  if (s.consumed != nullptr) {
    ring.retire.push_back(s.consumed);
  }
  s.consumed = done;
}

__global__ void mamba_layer_batch_kernel(
    int num_slots, const int64_t *__restrict__ cpu_slot_ids,
    const int64_t *__restrict__ gpu_slot_ids, char *host_base,
    int64_t host_layer_offset, int64_t slot_stride, int64_t rank_byte_offset,
    int num_members, const MemberDev *__restrict__ members, bool is_h2d) {
  const int warps_per_block = blockDim.x >> 5;
  const int warp_in_block = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int total_warps = gridDim.x * warps_per_block;
  const int jobs = num_slots * num_members;
  for (int job = blockIdx.x * warps_per_block + warp_in_block; job < jobs;
       job += total_warps) {
    const int member_index = job / num_slots;
    const int slot_index = job - member_index * num_slots;
    const MemberDev member = members[member_index];
    const int64_t cpu_slot = cpu_slot_ids[slot_index];
    const int64_t gpu_slot = gpu_slot_ids[slot_index];
    char *host = host_base + cpu_slot * slot_stride + rank_byte_offset +
                 host_layer_offset + member.offset_in_layer;
    char *gpu = reinterpret_cast<char *>(member.gpu_base) +
                gpu_slot * member.gpu_block_stride;
    char *src = is_h2d ? host : gpu;
    char *dst = is_h2d ? gpu : host;
    const int64_t n8 = member.nbytes >> 3;
    for (int64_t i = lane; i < n8; i += 32) {
      unsigned long long value;
      asm volatile("ld.global.nc.u64 %0, [%1];"
                   : "=l"(value)
                   : "l"(reinterpret_cast<unsigned long long *>(src) + i)
                   : "memory");
      asm volatile("st.global.cg.u64 [%0], %1;" ::"l"(
                       reinterpret_cast<unsigned long long *>(dst) + i),
                   "l"(value)
                   : "memory");
    }
  }
}

} // namespace

void launch_mamba_layer_batch(const MambaBatchArgs &args, cudaStream_t stream) {
  if (args.num_slots <= 0 || args.members.empty()) {
    return;
  }
  if (args.cpu_slot_ids == nullptr || args.gpu_slot_ids == nullptr ||
      args.host_base == nullptr) {
    throw std::invalid_argument("mamba layer batch is missing a base pointer");
  }
  if (args.slot_stride <= 0 || (args.slot_stride % 8) != 0 ||
      (args.rank_byte_offset % 8) != 0 || (args.host_layer_offset % 8) != 0 ||
      (reinterpret_cast<uintptr_t>(args.host_base) % 8) != 0) {
    throw std::invalid_argument("mamba layer batch requires 8-byte alignment");
  }
  std::vector<MemberDev> table;
  table.reserve(args.members.size());
  int64_t cursor = 0;
  for (const MambaBatchMember &member : args.members) {
    if (member.nbytes <= 0 || (member.nbytes % 8) != 0 ||
        member.offset_in_layer != cursor || member.gpu_base == 0 ||
        member.gpu_block_stride < member.nbytes) {
      throw std::invalid_argument(
          "mamba layer batch member is misaligned or leaves a hole");
    }
    cursor += member.nbytes;
    table.push_back(MemberDev{member.offset_in_layer, member.nbytes,
                              member.gpu_base, member.gpu_block_stride});
  }
  const Staged staged = stage_member_table(
      table.data(), table.size() * sizeof(MemberDev), stream,
      args.index_off_copy_stream);
  const int threads = 256;
  int blocks = args.transfer_num_cta > 0 ? args.transfer_num_cta : 1;
  mamba_layer_batch_kernel<<<blocks, threads, 0, stream>>>(
      args.num_slots, args.cpu_slot_ids, args.gpu_slot_ids, args.host_base,
      args.host_layer_offset, args.slot_stride, args.rank_byte_offset,
      static_cast<int>(table.size()),
      static_cast<const MemberDev *>(staged.ptr), args.is_host_to_device);
  const cudaError_t launched = cudaGetLastError();
  if (launched != cudaSuccess) {
    throw std::runtime_error(std::string("mamba layer batch kernel: ") +
                             cudaGetErrorString(launched));
  }
  release_member_table(staged.slot, stream);
}

} // namespace flexkv
