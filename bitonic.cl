#ifndef BLOCK
#define BLOCK 512u   // кол-во элементов сортируемых в рабочей группе
#endif

#ifndef MERGE_WG_SIZE
#define MERGE_WG_SIZE 128u
#endif

__kernel void local_bitonic_sort(__global uint *data, const uint N)
{
    const uint gid = get_global_id(0);
    const uint lid = get_local_id(0);
    const uint group = get_group_id(0);
    const uint lsize = get_local_size(0);

    const uint elems_per_group = BLOCK;
    const uint start = group * elems_per_group;

    if (start >= N) return;

    __local uint sdata[BLOCK];

    // загрузка в объединенную локальную память
    for (uint i = lid; i < elems_per_group; i += lsize) {
        uint idx = start + i;
        sdata[i] = (idx < N) ? data[idx] : 0xFFFFFFFFu;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // локальная битонная сортировка
    for (uint k = 2; k <= elems_per_group; k <<= 1) {
        for (uint j = k >> 1; j > 0; j >>= 1) {
            barrier(CLK_LOCAL_MEM_FENCE);
            for (uint i = lid; i < elems_per_group; i += lsize) {
                uint ixj = i ^ j;
                if (ixj > i) {
                    uint dir = ((i & k) == 0);
                    uint a = sdata[i];
                    uint b = sdata[ixj];
                    if ((a > b) == dir) {
                        sdata[i] = b;
                        sdata[ixj] = a;
                    }
                }
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // обраная запись
    for (uint i = lid; i < elems_per_group; i += lsize) {
        uint idx = start + i;
        if (idx < N) data[idx] = sdata[i];
    }
}

static inline uint min_u(uint a, uint b) { return a < b ? a : b; }
static inline uint max_u(uint a, uint b) { return a > b ? a : b; }

uint merge_path_binary_search(__global const uint *A, uint a_len, __global const uint *B, uint b_len, uint diag)
{
    uint low = max_u(0u, diag > b_len ? diag - b_len : 0u);
    uint high = min_u(diag, a_len);
    while (low < high) {
        uint mid = (low + high) >> 1;
        uint a_val = A[mid];
        uint b_idx = diag - mid - 1;
        uint b_val = (b_idx < b_len) ? B[b_idx] : 0xFFFFFFFFu;
        if (a_val <= b_val) {
            low = mid + 1;
        } else {
            high = mid;
        }
    }
    return low;
}

__kernel void merge_pairs(__global const uint *input, __global uint *output, const uint N, const uint block_size)
{
    const uint group = get_group_id(0);      // в каждой группе соединяем 2 блока
    const uint local_id = get_local_id(0);
    const uint P = get_local_size(0);

    const ulong left = (ulong)group * (ulong)block_size * 2UL;
    if (left >= N) return;

    const uint a_len = (uint) min_u((ulong)block_size, (ulong)(N - left));
    const ulong right = left + (ulong)block_size;
    const uint b_len = (uint) (right < N ? min_u((ulong)block_size, (ulong)(N - right)) : 0u);
    const uint total = a_len + b_len;

    // если блок B отсутствует, то копируем A на выход
    if (b_len == 0) {
        // each thread copies a chunk of A to output
        const uint chunk = (total + P - 1) / P;
        const uint start_out = (uint)left;
        const uint tstart = local_id * chunk;
        const uint tend = min_u(total, tstart + chunk);
        for (uint t = tstart; t < tend; ++t) {
            output[start_out + t] = input[left + t];
        }
        return;
    }

    // для каждого потока вычисляем начальный индекс (k) и кол-во элементов для создания
    const uint chunk = (total + P - 1) / P;
    const uint k_start = local_id * chunk;
    const uint k_end = min_u(total, k_start + chunk);

    if (k_start >= k_end) return;

    // для k_start находим такое разделение i, чтобы i в A и j = k_start - i в B
    uint i_start = merge_path_binary_search(input + left, a_len, input + right, b_len, k_start);
    uint j_start = k_start - i_start;
    uint out_idx = (uint)left + k_start;

    // объединяем до создания k_end - k_start
    uint produced = 0;
    uint need = k_end - k_start;

    // локальный цикл слияния: указатели продвижения i_start и j_start
    while (produced < need) {
        // Compare current heads
        uint a_val = (i_start < a_len) ? input[left + i_start] : 0xFFFFFFFFu;
        uint b_val = (j_start < b_len) ? input[right + j_start] : 0xFFFFFFFFu;
        if (a_val <= b_val) {
            output[out_idx++] = a_val;
            i_start++;
        } else {
            output[out_idx++] = b_val;
            j_start++;
        }
        ++produced;
    }
}

