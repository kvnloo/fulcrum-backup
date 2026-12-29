# cython: language_level=3, wraparound=False
"""Inner loops for the row stream. All buffers are supplied by the caller."""
import cython
from libc.stdint cimport int16_t, int32_t, int64_t, uint8_t, uint64_t


ctypedef fused Count:
    int32_t
    int64_t
    float
    double


ctypedef fused Index:
    int32_t
    int64_t


ctypedef fused Delta:
    int16_t
    int32_t
    int64_t


cdef inline uint64_t mixed(uint64_t z) noexcept nogil:
    z = (z ^ (z >> 30)) * <uint64_t>0xBF58476D1CE4E5B9
    z = (z ^ (z >> 27)) * <uint64_t>0x94D049BB133111EB
    return z ^ (z >> 31)


cpdef inline double uniform(uint64_t cell, uint64_t gene, uint64_t phase) noexcept nogil:
    return <double>((mixed(cell + gene) + phase) >> 11) * 1.1102230246251565e-16 + 5.551115123125783e-17


@cython.cdivision(True)
cpdef inline double quantile(double n, double u, double p, double first) noexcept nogil:
    """The short binomial recurrence in depth.kept, including its rounding order."""
    cdef double r = p
    cdef int k = 0
    if p > 0.5:
        r = 1.0 - p
        u = 1.0 - u
    if n == 1.0:
        k = u > 1.0 - r
    else:
        while u > first and k < n:
            u -= first
            k += 1
            first = first * (n - k + 1) / k * r / (1.0 - r)
    return n - k if p > 0.5 else k


def scan(const int64_t[::1] starts, const int64_t[::1] ends,
         const int64_t[::1] escape, const uint8_t[::1] code,
         const int16_t[::1] short_gap, const Index[::1] col,
         const Count[::1] val, const int32_t[::1] gap, const uint8_t[::1] number,
         const double[::1] keep, const int64_t[::1] row, const double[:, ::1] first,
         const uint64_t[::1] cells, const uint64_t[::1] genes, uint64_t phase,
         Py_ssize_t columns, Count[::1] result, Index[::1] idx, int64_t[::1] ptr,
         Count[::1] original, bint packed, bint moving, bint drop):
    """Visit requested rows in order. Keep large counts for the full NumPy law."""
    cdef Py_ssize_t t, i, j, pos = 0, loc = 0, n = 0, extra = 0, width = first.shape[1]
    cdef uint8_t symbol
    cdef double p = 1., u
    cdef Count x, y
    cdef uint64_t cell = 0
    cdef bint few = short_gap.shape[0] > 0
    with nogil:
        ptr[0] = 0
        for i in range(starts.shape[0]):
            j = -1
            if packed:
                pos = escape[i]
            if moving:
                p = keep[i]
                cell = cells[i]
                loc = row[i]
            for t in range(starts[i], ends[i]):
                if packed:
                    symbol = code[t]
                    if symbol:
                        j += gap[symbol]
                        x = number[symbol]
                    else:
                        j += short_gap[pos] if few else col[pos]
                        x = val[pos]
                        pos += 1
                else:
                    j = col[t]
                    x = val[t]
                if j < 0 or j >= columns:
                    raise ValueError("Column outside count matrix")
                y = x
                if p < 1.:
                    if 0 <= x <= width - 1 and x == <Py_ssize_t>x:
                        u = uniform(cell, genes[j], phase)
                        y = <Count>quantile(x, u, p, first[loc, <Py_ssize_t>x])
                    else:
                        extra += 1
                if not drop:
                    original[n] = x
                if not drop or y or not moving:
                    result[n] = y
                    idx[n] = <Index>j
                    n += 1
            ptr[i + 1] = n
    return n, extra


def encode(const int64_t[::1] ptr, const int32_t[::1] col, const Count[::1] count,
           uint8_t[::1] code, int64_t[::1] escape, uint64_t[::1] cells, uint64_t[::1] genes):
    """Pack a canonical block directly into its output, retaining both count hashes."""
    cdef Py_ssize_t i, j, t, k = 0, g, n
    cdef uint64_t z
    cdef Count x
    with nogil:
        escape[0] = 0
        for i in range(ptr.shape[0] - 1):
            j = -1
            z = 0
            for t in range(ptr[i], ptr[i + 1]):
                x = count[t]
                g = col[t] - j
                j = col[t]
                z += mixed(<uint64_t>x)
                if 1 <= x <= 8 and g > 0:
                    n = <Py_ssize_t>x
                    if x == n and g <= (1 << (8 - n)):
                        code[t] = <uint8_t>((2 * g - 1) << (n - 1))
                        continue
                code[t] = 0
                k += 1
            escape[i + 1] = k
            cells[i] = mixed(z)
            for t in range(ptr[i], ptr[i + 1]):
                genes[col[t]] += (<uint64_t>count[t]) * cells[i]
    return k


def exceptions(const int64_t[::1] ptr, const int32_t[::1] col, const Count[::1] count,
               const uint8_t[::1] code, Delta[::1] delta, Count[::1] values):
    """Copy each escape at the original count width, including 64-bit integers."""
    cdef Py_ssize_t i, t, k = 0, j
    with nogil:
        for i in range(ptr.shape[0] - 1):
            for t in range(ptr[i], ptr[i + 1]):
                if not code[t]:
                    j = col[t - 1] if t > ptr[i] else -1
                    delta[k] = <Delta>(col[t] - j)
                    values[k] = count[t]
                    k += 1
    return k


@cython.cdivision(True)
cdef inline double covariance(double a, double b) noexcept nogil:
    return a * a / max(a + b, 1.e-300)


def moments(const Count[::1] before, const Count[::1] after, const Index[::1] ids,
            const int64_t[::1] ptr, const float[::1] w,
            const double[:, ::1] h, const double[:, ::1] a1, const double[:, ::1] a2,
            const double[:, ::1] g, const double[:, ::1] b1, const double[:, ::1] b2,
            const double[::1] hp, const double[::1] ap1, const double[::1] ap2,
            const double[::1] hn, const double[::1] bn1, const double[::1] bn2,
            double[:, ::1] out, float[::1] change):
    """Two factorial terms for old/new and new/new, in the original CSR order."""
    cdef Py_ssize_t i, j, u, v, t, high = 0
    cdef double s1, s2, t1, t2, single, pair, n, first, second, common, same
    with nogil:
        for i in range(ptr.shape[0] - 1):
            first = second = common = same = 0.
            for t in range(ptr[i], ptr[i + 1]):
                n = after[t]
                if 0 <= before[t] <= h.shape[1] - 1 and before[t] == <Py_ssize_t>before[t]:
                    u = <Py_ssize_t>before[t]
                    v = <Py_ssize_t>after[t]
                    change[t] = <float>(g[i, v] - h[i, u])
                    if not v:
                        continue
                    s1, s2, t1, t2 = a1[i, u], a2[i, u], b1[i, v], b2[i, v]
                else:
                    j = high
                    high += 1
                    change[t] = <float>(hn[j] - hp[j])
                    if not n:
                        continue
                    s1, s2, t1, t2 = ap1[j], ap2[j], bn1[j], bn2[j]
                if w.shape[0]:
                    single = w[ids[t]] * n
                    if Count is float:
                        # g_h, n_h and their successive products are float32 in with_fewer.
                        single = <float>single
                        pair = <float>(single * <float>(n - 1.))
                        pair = <float>(pair / 2.)
                    else:
                        pair = single * (n - 1.) / 2.
                    first += single * s1 * t1
                    second += pair * s2 * t2
                    common += single * t1 * t1
                    same += pair * t2 * t2
            out[i, 0] = covariance(first, second)
            out[i, 1] = covariance(common, same)
    return high


def noise(const Count[::1] x, const Index[::1] ids, const int64_t[::1] ptr,
          const double[::1] weight, const double[:, ::1] one, const double[:, ::1] two,
          const double[::1] large1, const double[::1] large2,
          double[::1] row, double[:, ::1] columns):
    """First and second factorial parts, in the order of two sparse bincounts."""
    cdef Py_ssize_t i, j, t, n, high = 0
    cdef double a, b, c, d
    with nogil:
        for i in range(ptr.shape[0] - 1):
            a = b = 0.
            for t in range(ptr[i], ptr[i + 1]):
                j = ids[t]
                if 0 <= x[t] <= one.shape[1] - 1 and x[t] == <Py_ssize_t>x[t]:
                    n = <Py_ssize_t>x[t]
                    c = one[i, n]
                    d = two[i, n]
                else:
                    c = large1[high]
                    d = large2[high]
                    high += 1
                columns[0, j] += c
                columns[1, j] += d
                a += c * weight[j]
                b += d * weight[j]
            row[i] = covariance(a, b)
    return high
