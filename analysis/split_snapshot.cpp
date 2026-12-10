// split_snapshot.cpp
//
// Purpose: Re-split GPLUM snapshot data into the set of per-rank input files
//          that a DISTRIBUTED_IO build of GPLUM reads, so that every run and
//          every (nodes x procs/node) configuration starts from the
//          IDENTICAL physical system.  (With makeInit=1 under DISTRIBUTED_IO,
//          the initial condition depends on seed AND on the rank count --
//          disk.h uses srand48(seed + rank) -- so different configurations
//          are different random realizations.  A fixed particle set removes
//          that variation.)
//
//          Input is either ONE plain particle file ("initial.dat") or,
//          directly, the WHOLE SET of per-rank snapshot files of an existing
//          run (--snap-in) -- no intermediate merged file is needed.
//
// ============================================================================
// FULL WORKFLOW
// ============================================================================
//
// STEP 0: build this tool (standalone; no MPI/CUDA needed; login node is fine)
//
//   g++ -O2 -std=c++17 -pthread -o split_snapshot split_snapshot.cpp
//
// STEP 1 (direct mode; recommended): split straight from a snapshot set
//
//   ./split_snapshot result/snap000000.dat800_r* --snap-in \
//                    --nodes 200 --ppn 8 --out-base initial.dat -o /work/.../ic
//       -> /work/.../ic/initial.dat1600_r0000 ... _r1599
//
//   --snap-in strips the 1-line FileHeader of EVERY input file and treats
//   the rest as one concatenated particle list (the shell glob expands in
//   rank order).  Time and id_next of the OUTPUT headers are defaulted
//   (time = 0, id_next = max_id + 2), which is what a fixed benchmark IC
//   needs.  Add --header-in to instead propagate time / id_next / energies
//   from the FIRST input file's header (e.g. to continue a run at its
//   snapshot time under a different rank count).
//
// STEP 1' (two-stage alternative): merge once, then split the merged file
//
//   for f in result/snap000000.dat800_r*; do tail -n +2 "$f"; done > initial.dat
//   ./split_snapshot initial.dat --nodes 200 --ppn 8
//
//   Useful when you want to archive one canonical initial.dat.  A single
//   headerless input needs no --snap-in; a single input WITH a header line
//   works with --header-in alone.
//
// STEP 2: point GPLUM at the BASE path (no <nproc>/_rXXXX suffix)
//
//   In parameter.dat:
//     init_file = <outdir>/initial.dat   (makeInit off)
//     header    = 1                      (the per-rank files WRITTEN BY THIS
//                                         TOOL always carry a FileHeader)
//
// NOTES
//   * The job's TOTAL rank count must equal the nproc used for splitting --
//     the rank count is embedded in the file names, so a mismatch simply
//     fails to open (no silent corruption).  Re-run STEP 1 per configuration.
//     Ranks >= 10000 are fine: "%04d" is a MINIMUM width, so both this tool
//     and FDPS write/read 5-digit suffixes symmetrically.
//   * With multiple inputs, give the glob for ALL rank files (e.g. _r* not
//     _r0*): a missing file shrinks N silently, so ALWAYS check the summary
//     line "N (particles)" against the expected total.
//   * For very large input sets (>~10^4 files) the expanded glob can exceed
//     the kernel's ARG_MAX command-line limit -- pass --list FILE instead
//     (one path per line; build it with a shell loop, which has no such
//     limit).  Input ORDER only decides which particle lands on which
//     output rank; any fixed order is physically equivalent (FDPS
//     redistributes by domain at the first exchangeParticle).
//   * --out-base is REQUIRED with multiple inputs (otherwise the first
//     input's name would be used, which is never what you want).
//   * ASCII snapshots only (the binary restart path is not handled).
//   * Chaotic divergence still grows DURING a run (OpenMP summation order),
//     so for benchmarks also keep the measured step count short.
//
// ============================================================================
// FORMAT DETAILS
// ============================================================================
//
// FDPS naming convention:
//   FDPS's readParticleAscii(file, "%s%.0d_r%04d", header) opens, per rank,
//   sprintf(name, "%s%.0d_r%04d", filename, nproc, rank)
//   (FDPS/src/particle_system.hpp:224; GPLUM side: main_p3t.cpp:266).
//   Hence output name = <base path><nproc>_r<rank, 4 digits>.
//
// Each OUTPUT file = a 1-line FileHeader + that rank's particle rows:
//   time(%20.15e)  n_body(%d, THIS rank's count)  id_next(%lld)
//   + 10 energy fields (%20.15e) -- matching FileHeader::writeAscii /
//   readAscii in energy.h.  With --header-in the time, id_next and energies
//   are propagated from the first input's header; otherwise energies are 0
//   (the runtime then takes the reference energy e_init from its first
//   energy evaluation, so energy.dat still reports a meaningful error)
//   and id_next defaults to max_id + 2 (the runtime does id_next = header-1
//   and then maxes over the actual ids, so max_id+2 yields the next free
//   id).  Particle lines are copied verbatim (column 1 = id); the id order
//   and the block partition across ranks do not matter physically -- FDPS
//   redistributes by domain at the first exchangeParticle.
//
// ============================================================================
// PERFORMANCE (designed for N = 10^9, ~150-200 GB ASCII)
// ============================================================================
//   Pass 1  : parallel chunked block scan (memchr-driven, no per-line
//             strings) over the logical concatenation of all inputs,
//             counting particle lines, tracking max_id, and recording
//             line-start anchors about every ANCHOR_STEP-th line.
//   Boundary: each rank boundary is located from the nearest anchor with a
//             short forward scan, so exact byte ranges are known before any
//             output is written.
//   Pass 2  : pure byte copy (pread + fwrite of large blocks; no line
//             parsing), parallelized over output files with --threads
//             workers; input headers (--snap-in) are excluded byte ranges.
//   Interior blank lines are copied verbatim but never counted -- GPLUM's
//   fscanf-based reader skips whitespace, so they are harmless.
//   Parallel reads need Lustre striping on the inputs to pay off
//   (lfs setstripe on the directory BEFORE the files are created).
//   Tuning: --threads T, --bufsize BYTES (I/O block size, default 16 MiB).

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <iostream>
#include <vector>
#include <thread>
#include <atomic>
#include <chrono>
#include <algorithm>
#include <fcntl.h>
#include <unistd.h>
#include <sys/types.h>
#include <sys/stat.h>

namespace {

constexpr long long ANCHOR_STEP = 1024;     // particle lines per recorded anchor
constexpr size_t    LINE_PREFIX = 1024;     // bytes of a line kept for id/header parsing

// Whether the byte is horizontal/vertical whitespace (line content test).
inline bool isWs(char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\f' || c == '\v';
}

// Read the first token of the line prefix as a long long (the id).
bool parseFirstToken(const char* s, size_t len, long long& out) {
    size_t i = 0;
    while (i < len && (s[i] == ' ' || s[i] == '\t')) ++i;
    if (i >= len) return false;
    char buf[64];
    size_t n = std::min(len - i, sizeof(buf) - 1);
    std::memcpy(buf, s + i, n);
    buf[n] = '\0';
    char* end = nullptr;
    out = std::strtoll(buf, &end, 10);
    return end != buf;
}

// Build the base path by replacing the given path's directory with OUTDIR.
std::string makeBasePath(const std::string& input, const std::string& outdir) {
    if (outdir.empty()) return input;
    size_t slash = input.find_last_of("/\\");
    std::string basename = (slash == std::string::npos) ? input : input.substr(slash + 1);
    std::string dir = outdir;
    if (!dir.empty() && dir.back() != '/') dir += '/';
    return dir + basename;
}

// Generate a per-rank file name following the FDPS convention.
std::string rankFileName(const std::string& base, int nproc, int rank) {
    char buf[1024];
    std::snprintf(buf, sizeof(buf), "%s%.0d_r%04d", base.c_str(), nproc, rank);
    return std::string(buf);
}

struct HeaderInfo {
    double    time    = 0.0;
    int       nbody   = -1;
    long long id_next = 0;
    double    e[10]   = {0,0,0,0,0,0,0,0,0,0};
    bool      have    = false;
};

// One input file in the logical concatenation
struct InFile {
    std::string path;
    long long   size       = 0;   // bytes
    long long   gstart     = 0;   // global offset of byte 0 of this file
    long long   header_end = 0;   // global offset just AFTER this file's header
                                  // line (== gstart when headers are not stripped)
};

struct MultiIn {
    std::vector<InFile>    files;      // sorted by gstart; zero-size files excluded
    std::vector<long long> starts;     // gstart of each file (for binary search)
    long long              total = 0;  // total logical size
    bool                   strip = false;  // strip the first line of every file
};

// Positional reader over the logical concatenation.  Keeps one fd open (the
// file of the most recent access), so sequential use touches few files and
// never exhausts the fd limit even with thousands of inputs.
struct Reader {
    const MultiIn& m;
    int idx = -1, fd = -1;
    explicit Reader(const MultiIn& mi) : m(mi) {}
    ~Reader() { if (fd >= 0) ::close(fd); }
    Reader(const Reader&) = delete;
    Reader& operator=(const Reader&) = delete;

    // Read up to n bytes at global offset goff.  Short reads occur at file
    // boundaries; returns 0 at logical EOF, -1 on error.
    ssize_t preadg(char* dst, size_t n, long long goff) {
        if (goff >= m.total) return 0;
        size_t k = static_cast<size_t>(
            std::upper_bound(m.starts.begin(), m.starts.end(), goff) - m.starts.begin()) - 1;
        const InFile& F = m.files[k];
        if (static_cast<int>(k) != idx) {
            if (fd >= 0) ::close(fd);
            fd = ::open(F.path.c_str(), O_RDONLY);
            idx = static_cast<int>(k);
            if (fd < 0) return -1;
        }
        long long local = goff - F.gstart;
        size_t want = static_cast<size_t>(std::min<long long>(
            static_cast<long long>(n), F.size - local));
        return ::pread(fd, dst, want, local);
    }
};

// Is `off` the global offset of some input file's first byte?  (Only such
// lines are stripped headers; valid because every file starts a new line.)
inline bool isFileStart(const MultiIn& m, long long off) {
    return m.strip &&
        std::binary_search(m.starts.begin(), m.starts.end(), off);
}

// Build the input table: sizes, global offsets, per-file header extents.
// Also validates that every file except the last ends with a newline (the
// concatenation is then line-safe).
bool buildMultiIn(const std::vector<std::string>& paths, bool strip, MultiIn& m) {
    m.strip = strip;
    long long g = 0;
    for (const auto& p : paths) {
        struct stat st;
        if (::stat(p.c_str(), &st) != 0) {
            std::cerr << "Error: cannot stat input file: " << p << "\n";
            return false;
        }
        if (st.st_size == 0) continue;   // empty file contributes nothing
        InFile f;
        f.path = p;
        f.size = st.st_size;
        f.gstart = g;
        f.header_end = g;                // filled below when stripping
        g += f.size;
        m.files.push_back(std::move(f));
    }
    m.total = g;
    for (auto& f : m.files) m.starts.push_back(f.gstart);

    for (size_t k = 0; k < m.files.size(); ++k) {
        InFile& f = m.files[k];
        int fd = ::open(f.path.c_str(), O_RDONLY);
        if (fd < 0) { std::cerr << "Error: cannot open " << f.path << "\n"; return false; }
        // Concatenation is line-safe only if the file ends with '\n'
        if (k + 1 < m.files.size()) {
            char c;
            if (::pread(fd, &c, 1, f.size - 1) != 1 || c != '\n') {
                std::cerr << "Error: " << f.path << " does not end with a newline; "
                             "multi-file input requires newline-terminated files\n";
                ::close(fd);
                return false;
            }
        }
        // Header extent = first line (only needed when stripping)
        if (strip) {
            char buf[4096];
            long long off = 0;
            f.header_end = f.gstart + f.size;   // fallback: whole file is the header
            while (off < f.size) {
                ssize_t got = ::pread(fd, buf, sizeof(buf), off);
                if (got <= 0) break;
                const char* nl = static_cast<const char*>(std::memchr(buf, '\n', got));
                if (nl) { f.header_end = f.gstart + off + (nl - buf) + 1; break; }
                off += got;
            }
        }
        ::close(fd);
    }
    return true;
}

// Parse the FIRST input file's header line into `h` (for --header-in).
bool parseFirstHeader(const MultiIn& m, HeaderInfo& h) {
    if (m.files.empty()) return false;
    const InFile& f = m.files.front();
    char buf[LINE_PREFIX];
    int fd = ::open(f.path.c_str(), O_RDONLY);
    if (fd < 0) { std::cerr << "Error: cannot open " << f.path << "\n"; return false; }
    ssize_t got = ::pread(fd, buf, sizeof(buf) - 1, 0);
    ::close(fd);
    if (got <= 0) { std::cerr << "Error: cannot read " << f.path << "\n"; return false; }
    buf[got] = '\0';
    if (char* nl = std::strchr(buf, '\n')) *nl = '\0';
    int nf = std::sscanf(buf,
        "%lf %d %lld %lf %lf %lf %lf %lf %lf %lf %lf %lf %lf",
        &h.time, &h.nbody, &h.id_next,
        &h.e[0], &h.e[1], &h.e[2], &h.e[3], &h.e[4],
        &h.e[5], &h.e[6], &h.e[7], &h.e[8], &h.e[9]);
    if (nf != 13) {
        std::cerr << "Error: --header-in given but the first line of "
                  << f.path << " is not a 13-column FileHeader (parsed "
                  << nf << " fields)\n";
        return false;
    }
    h.have = true;
    return true;
}

struct ScanOut {
    long long N       = 0;      // particle (non-blank, non-header) line count
    long long max_id  = 0;
    bool      have_id = false;
    // (global particle line index, global byte offset of that line's start),
    // sorted by index; the gap between consecutive anchors is < ANCHOR_STEP
    std::vector<std::pair<long long,long long>> anchors;
};

// Per-chunk result of the parallel pass 1
struct ChunkOut {
    long long N       = 0;
    long long max_id  = 0;
    bool      have_id = false;
    std::vector<std::pair<long long,long long>> anchors;  // (LOCAL idx, offset)
    std::string err;
};

// First line-start offset at or after `from` (a line starts at offset 0 or
// right after a '\n').  Returns m.total if there is none.
long long findLineStart(const MultiIn& m, long long from, size_t bufsz) {
    if (from <= 0) return 0;
    Reader rd(m);
    std::vector<char> buf(std::min(bufsz, size_t(1) << 20));
    long long pos = from - 1;
    while (pos < m.total) {
        ssize_t got = rd.preadg(buf.data(), buf.size(), pos);
        if (got <= 0) break;
        const char* nl = static_cast<const char*>(std::memchr(buf.data(), '\n', got));
        if (nl) return pos + (nl - buf.data()) + 1;
        pos += got;
    }
    return m.total;
}

// --- Pass 1 worker: scan the lines whose START offset lies in
// [start, range_end).  A line extending beyond range_end is still finished
// by this worker (the next chunk's worker begins at the next line start).
// Lines starting at a file's first byte are stripped headers (--snap-in /
// --header-in) and are neither counted nor parsed.
bool scanRange(const MultiIn& m, long long start, long long range_end,
               size_t bufsz, ChunkOut& out) {
    if (start >= range_end) return true;
    Reader rd(m);
    std::vector<char> buf(bufsz);
    long long pos = start;
    long long line_start = start;
    char      prefix[LINE_PREFIX];
    size_t    prefix_len = 0;
    bool      overlong = false;
    bool      done = false;

    auto endLine = [&](long long next_line_start) {
        bool nonblank = overlong;
        for (size_t i = 0; i < prefix_len && !nonblank; ++i)
            if (!isWs(prefix[i])) nonblank = true;
        if (nonblank && !isFileStart(m, line_start)) {
            if (out.N % ANCHOR_STEP == 0) out.anchors.push_back({out.N, line_start});
            long long id;
            if (parseFirstToken(prefix, prefix_len, id)) {
                if (!out.have_id || id > out.max_id) { out.max_id = id; out.have_id = true; }
            }
            ++out.N;
        }
        line_start = next_line_start;
        prefix_len = 0;
        overlong = false;
        if (line_start >= range_end) done = true;
    };

    while (!done && pos < m.total) {
        ssize_t got = rd.preadg(buf.data(), buf.size(), pos);
        if (got < 0) { out.err = "read failed"; return false; }
        if (got == 0) break;
        const char* p   = buf.data();
        const char* end = buf.data() + got;
        while (p < end && !done) {
            const char* nl = static_cast<const char*>(std::memchr(p, '\n', end - p));
            const char* stop = nl ? nl : end;
            size_t room = LINE_PREFIX - prefix_len;
            size_t take = std::min(room, static_cast<size_t>(stop - p));
            std::memcpy(prefix + prefix_len, p, take);
            prefix_len += take;
            if (static_cast<size_t>(stop - p) > take) overlong = true;
            if (!nl) break;
            long long nl_off = pos + (nl - buf.data());
            endLine(nl_off + 1);
            p = nl + 1;
        }
        pos += got;
    }
    if (!done && (prefix_len > 0 || overlong)) endLine(m.total);
    return true;
}

// --- Pass 1 driver: chunk the logical input and scan in parallel ----------
bool scanParallel(const MultiIn& m, size_t bufsz, int nthreads, ScanOut& out) {
    if (m.total == 0) return true;

    const long long chunk_min = static_cast<long long>(std::max(bufsz, size_t(1) << 20));
    int t = static_cast<int>(std::max<long long>(1,
                std::min<long long>(nthreads, m.total / chunk_min)));

    std::vector<long long> cb(t + 1), starts(t);
    for (int i = 0; i <= t; ++i) cb[i] = m.total * i / t;
    starts[0] = 0;
    for (int i = 1; i < t; ++i) starts[i] = findLineStart(m, cb[i], bufsz);

    std::vector<ChunkOut> res(t);
    {
        std::vector<std::thread> pool;
        for (int i = 0; i < t; ++i)
            pool.emplace_back([&, i]() { scanRange(m, starts[i], cb[i + 1], bufsz, res[i]); });
        for (auto& th : pool) th.join();
    }
    for (int i = 0; i < t; ++i) {
        if (!res[i].err.empty()) {
            std::cerr << "Error: pass 1 (chunk " << i << "): " << res[i].err << "\n";
            return false;
        }
    }

    // Merge: prefix-sum the chunk counts to globalize the anchor indices
    long long prefix_n = 0;
    for (int i = 0; i < t; ++i) {
        for (auto& a : res[i].anchors) out.anchors.push_back({a.first + prefix_n, a.second});
        prefix_n += res[i].N;
        if (res[i].have_id && (!out.have_id || res[i].max_id > out.max_id)) {
            out.max_id = res[i].max_id;
            out.have_id = true;
        }
    }
    out.N = prefix_n;
    return true;
}

// --- Boundary resolution ---------------------------------------------------
// Byte offset of the start of particle line index L (0 <= L < N), found from
// the nearest anchor with a short forward scan (< ANCHOR_STEP lines).
long long lineOffset(const MultiIn& m, const ScanOut& s, long long L,
                     Reader& rd, std::vector<char>& buf) {
    auto it = std::upper_bound(s.anchors.begin(), s.anchors.end(), L,
        [](long long v, const std::pair<long long,long long>& a) { return v < a.first; });
    --it;
    const long long skip = L - it->first;
    long long pos = it->second;
    if (skip == 0) return pos;

    long long particles_seen = 0;   // the line at pos is particle #0 (relative)
    long long line_start = pos;
    bool nonblank = false;
    for (;;) {
        ssize_t got = rd.preadg(buf.data(), buf.size(), pos);
        if (got <= 0) {
            if (nonblank && !isFileStart(m, line_start) && particles_seen == skip)
                return line_start;
            return m.total;   // should not happen for valid L
        }
        const char* p   = buf.data();
        const char* end = buf.data() + got;
        while (p < end) {
            const char* nl = static_cast<const char*>(std::memchr(p, '\n', end - p));
            const char* stop = nl ? nl : end;
            if (!nonblank) {
                for (const char* q = p; q < stop; ++q)
                    if (!isWs(*q)) { nonblank = true; break; }
            }
            if (!nl) break;
            long long nl_off = pos + (nl - buf.data());
            // A particle line is examined at its END; the comparison runs
            // before the increment, so the target is returned at its own
            // line start.  Stripped headers are not particles.
            if (nonblank && !isFileStart(m, line_start)) {
                if (particles_seen == skip) return line_start;
                ++particles_seen;
            }
            line_start = nl_off + 1;
            nonblank = false;
            p = nl + 1;
        }
        pos += got;
    }
}

void usage(const char* prog) {
    std::cerr <<
"Usage: " << prog << " <input> [<input2> ...] (--nproc R | --nodes N --ppn P)\n"
"                       [--snap-in] [--header-in] [--out-base NAME]\n"
"                       [--time T] [--id-next V] [-o OUTDIR]\n"
"                       [--threads T] [--bufsize BYTES]\n"
"\n"
"  <input> ...        particle data: one plain file, or a whole per-rank\n"
"                     snapshot set (shell glob, e.g. snap000000.dat800_r*)\n"
"  --list FILE        read input paths from FILE (one per line, in order);\n"
"                     use instead of a glob when the file count is large\n"
"                     enough to hit the ARG_MAX command-line limit\n"
"  --nproc R          total OUTPUT rank count\n"
"  --nodes N --ppn P  total ranks = N*P (procs/node)\n"
"  --snap-in          every input file begins with a 1-line FileHeader,\n"
"                     which is stripped (use for snapshot sets)\n"
"  --header-in        propagate time/id_next/energies from the FIRST\n"
"                     input's header (implies stripping that header line)\n"
"  --out-base NAME    base name of the outputs (REQUIRED for multiple\n"
"                     inputs; default for a single input: its own name)\n"
"  --time T           header time field   (default: --header-in value, else 0)\n"
"  --id-next V        header id_next      (default: --header-in value, else max_id + 2)\n"
"  -o, --outdir DIR   output directory    (default: out-base's dir)\n"
"  --threads T        worker threads for pass 1 (scan) and pass 2 (copy)\n"
"                     (default: min(16, hardware))\n"
"  --bufsize BYTES    I/O block size      (default 16 MiB, min 4096)\n";
}

} // namespace

int main(int argc, char** argv) {
    std::vector<std::string> inputs;
    long long nproc = -1;
    long long nodes = -1, ppn = -1;
    bool   snap_in = false;
    bool   header_in = false;
    bool   time_override = false;
    double time = 0.0;
    bool   id_next_override = false;
    long long id_next_val = 0;
    std::string outdir;
    std::string out_base;
    long long threads_opt = -1;
    long long bufsz_opt = -1;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* name) -> std::string {
            if (i + 1 >= argc) { std::cerr << "Error: " << name << " needs a value\n"; std::exit(1); }
            return argv[++i];
        };
        if      (a == "--nproc")    nproc = std::stoll(need("--nproc"));
        else if (a == "--nodes")    nodes = std::stoll(need("--nodes"));
        else if (a == "--ppn")      ppn   = std::stoll(need("--ppn"));
        else if (a == "--snap-in")  snap_in = true;
        else if (a == "--header-in") header_in = true;
        else if (a == "--list") {
            std::string lp = need("--list");
            FILE* lf = std::fopen(lp.c_str(), "r");
            if (!lf) { std::cerr << "Error: cannot open --list file: " << lp << "\n"; return 1; }
            char line[4096];
            while (std::fgets(line, sizeof(line), lf)) {
                std::string s(line);
                while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
                if (!s.empty()) inputs.push_back(s);
            }
            std::fclose(lf);
        }
        else if (a == "--out-base") out_base = need("--out-base");
        else if (a == "--time")     { time = std::stod(need("--time")); time_override = true; }
        else if (a == "--id-next")  { id_next_val = std::stoll(need("--id-next")); id_next_override = true; }
        else if (a == "--threads")  threads_opt = std::stoll(need("--threads"));
        else if (a == "--bufsize")  bufsz_opt = std::stoll(need("--bufsize"));
        else if (a == "-o" || a == "--outdir") outdir = need("-o/--outdir");
        else if (a == "-h" || a == "--help") { usage(argv[0]); return 0; }
        else if (!a.empty() && a[0] == '-') { std::cerr << "Error: unknown option '" << a << "'\n"; usage(argv[0]); return 1; }
        else inputs.push_back(a);
    }

    if (inputs.empty()) { std::cerr << "Error: input file(s) required\n"; usage(argv[0]); return 1; }
    if (inputs.size() > 1 && out_base.empty()) {
        std::cerr << "Error: --out-base NAME is required with multiple inputs\n";
        return 1;
    }
    if (out_base.empty()) out_base = inputs[0];

    if (nproc < 0) {
        if (nodes > 0 && ppn > 0) nproc = nodes * ppn;
        else { std::cerr << "Error: specify --nproc, or --nodes and --ppn\n"; usage(argv[0]); return 1; }
    }
    if (nproc <= 0) { std::cerr << "Error: nproc must be > 0 (got " << nproc << ")\n"; return 1; }

    const size_t bufsz = (bufsz_opt > 0) ? static_cast<size_t>(std::max<long long>(bufsz_opt, 4096))
                                         : (size_t(16) << 20);
    unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0) hw = 4;
    const int nthreads = (threads_opt > 0) ? static_cast<int>(threads_opt)
                                           : static_cast<int>(std::min<unsigned>(hw, 16));

    const auto t0 = std::chrono::steady_clock::now();

    // --- Input table (sizes, offsets, header extents) ---
    MultiIn m;
    if (!buildMultiIn(inputs, snap_in || header_in, m)) return 1;
    if (m.total == 0) { std::cerr << "Error: input is empty\n"; return 1; }

    HeaderInfo hdr;
    if (header_in && !parseFirstHeader(m, hdr)) return 1;

    // --- Pass 1: parallel chunked block scan (count, max_id, anchors) ---
    ScanOut scan;
    if (!scanParallel(m, bufsz, nthreads, scan)) return 1;

    const long long N = scan.N;
    if (N == 0) { std::cerr << "Error: no particle lines found\n"; return 1; }
    if (hdr.have && inputs.size() == 1 && hdr.nbody >= 0 && hdr.nbody != N) {
        std::cerr << "Warning: header n_body (" << hdr.nbody << ") != counted particle lines ("
                  << N << "); proceeding with the counted value.\n";
    }

    // Priority: explicit option > input header > fallback
    if (!time_override && hdr.have) time = hdr.time;
    long long id_next = id_next_override ? id_next_val
                      : (hdr.have        ? hdr.id_next
                                         : scan.max_id + 2);

    if (nproc > N) {
        std::cerr << "Warning: nproc (" << nproc << ") > N (" << N << "); "
                  << "trailing ranks will have 0 particles (header-only files).\n";
    }

    const auto t1 = std::chrono::steady_clock::now();

    // --- Boundary resolution: byte offset of each rank's first line ---
    const long long n_per = N / nproc;
    const long long rem   = N % nproc;
    std::vector<long long> bound(static_cast<size_t>(nproc) + 1);
    {
        Reader rd(m);
        // Small buffer: each boundary needs to skip < ANCHOR_STEP lines
        // (~a few hundred KB), so a large block would be wasted read volume.
        std::vector<char> buf(size_t(256) << 10);
        for (long long r = 0; r < nproc; ++r) {
            long long L = r * n_per + std::min(r, rem);
            bound[static_cast<size_t>(r)] = (L < N) ? lineOffset(m, scan, L, rd, buf) : m.total;
        }
        bound[static_cast<size_t>(nproc)] = m.total;
    }

    const auto t2 = std::chrono::steady_clock::now();

    // --- Pass 2: parallel raw byte copy to the per-rank files ---
    // Within a rank's byte range, the stripped header lines of any input
    // file beginning inside the range are EXCLUDED intervals.
    std::string base = makeBasePath(out_base, outdir);
    std::atomic<long long> next_rank(0);
    std::atomic<bool> failed(false);

    auto worker = [&]() {
        Reader rd(m);
        std::vector<char> buf(bufsz);

        // Copy [a,b) skipping nothing; returns false on error, tracks last byte
        auto copySpan = [&](FILE* fp, long long a, long long b, char& last) -> bool {
            while (a < b) {
                size_t want = static_cast<size_t>(std::min<long long>(b - a, (long long)buf.size()));
                ssize_t got = rd.preadg(buf.data(), want, a);
                if (got <= 0) return false;
                if (std::fwrite(buf.data(), 1, static_cast<size_t>(got), fp) != static_cast<size_t>(got))
                    return false;
                last = buf[static_cast<size_t>(got) - 1];
                a += got;
            }
            return true;
        };

        for (;;) {
            long long r = next_rank.fetch_add(1);
            if (r >= nproc || failed) break;
            long long n_local = n_per + (r < rem ? 1 : 0);
            std::string fname = rankFileName(base, static_cast<int>(nproc), static_cast<int>(r));
            FILE* fp = std::fopen(fname.c_str(), "w");
            if (!fp) {
                std::cerr << "Error: cannot open output file: " << fname << "\n";
                failed = true; break;
            }
            // Output header (matches FileHeader::writeAscii in energy.h)
            std::fprintf(fp,
                "%20.15e\t%d\t%lld\t%20.15e\t%20.15e\t%20.15e\t%20.15e\t%20.15e\t%20.15e\t%20.15e\t%20.15e\t%20.15e\t%20.15e\n",
                time, static_cast<int>(n_local), id_next,
                hdr.e[0], hdr.e[1], hdr.e[2], hdr.e[3], hdr.e[4],
                hdr.e[5], hdr.e[6], hdr.e[7], hdr.e[8], hdr.e[9]);

            long long a = bound[static_cast<size_t>(r)];
            long long b = bound[static_cast<size_t>(r) + 1];
            char last = '\n';
            bool ok = true;
            if (m.strip) {
                // Files whose first byte lies inside (a, b): their header
                // lines are excluded from the copy
                size_t k = static_cast<size_t>(
                    std::upper_bound(m.starts.begin(), m.starts.end(), a) - m.starts.begin());
                long long seg = a;
                for (; k < m.files.size() && m.files[k].gstart < b; ++k) {
                    ok = ok && copySpan(fp, seg, m.files[k].gstart, last);
                    seg = std::min(m.files[k].header_end, b);
                    if (!ok) break;
                }
                ok = ok && copySpan(fp, seg, b, last);
            } else {
                ok = copySpan(fp, a, b, last);
            }
            if (!ok) {
                std::cerr << "Error: copy failed for " << fname << "\n";
                failed = true;
            }
            if (ok && b > a && last != '\n') std::fputc('\n', fp);
            std::fclose(fp);
        }
    };

    {
        std::vector<std::thread> pool;
        int nt = std::max(1, std::min<int>(nthreads, static_cast<int>(nproc)));
        for (int t = 0; t < nt; ++t) pool.emplace_back(worker);
        for (auto& th : pool) th.join();
    }
    if (failed) { std::cerr << "Error: pass 2 failed\n"; return 1; }

    const auto t3 = std::chrono::steady_clock::now();
    auto sec = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
        return std::chrono::duration<double>(b - a).count();
    };

    // --- Summary ---
    std::string f_first = rankFileName(base, static_cast<int>(nproc), 0);
    std::string f_last  = rankFileName(base, static_cast<int>(nproc), static_cast<int>(nproc - 1));
    long long min_local = n_per, max_local = n_per + (rem > 0 ? 1 : 0);

    std::cerr << "==== split_snapshot summary ====\n";
    std::cerr << "inputs           : " << inputs.size() << " file(s), "
              << m.total << " bytes total\n";
    std::cerr << "N (particles)    : " << N << "\n";
    std::cerr << "nproc (ranks)    : " << nproc << "\n";
    std::cerr << "input headers    : " << (m.strip ? "stripped" : "none")
              << (hdr.have ? ", values propagated (--header-in)" : "") << "\n";
    std::cerr << "max_id           : " << scan.max_id << "\n";
    std::cerr << "id_next (header) : " << id_next
              << (id_next_override ? "  (override)"
                                   : hdr.have ? "  (from input header)"
                                              : "  (= max_id+2)") << "\n";
    std::cerr << "time (header)    : " << time
              << (time_override ? "  (override)"
                                : hdr.have ? "  (from input header)" : "") << "\n";
    std::cerr << "particles/rank   : min " << min_local << ", max " << max_local << "\n";
    std::cerr << "files created    : " << nproc << "\n";
    std::cerr << "first file       : " << f_first << "\n";
    std::cerr << "last  file       : " << f_last  << "\n";
    std::cerr << "GPLUM base path  : " << base << "\n";
    std::cerr << "timing [s]       : scan " << sec(t0,t1)
              << ", boundaries " << sec(t1,t2)
              << ", copy (x" << std::max(1, std::min<int>(nthreads, static_cast<int>(nproc)))
              << " threads) " << sec(t2,t3) << "\n";
    std::cerr << "================================\n";
    std::cerr << "Runtime notes:\n";
    std::cerr << "  1. Set `header = 1` in parameter.dat (enable bHeader).\n";
    std::cerr << "  2. Run the production job with the same total rank count nproc=" << nproc
              << " as used for splitting (nproc is embedded in the file names, so a mismatch is unreadable).\n";
    std::cerr << "  3. Pass GPLUM `-i " << base << "` (the original path, without nproc/_rXXXX).\n";

    return 0;
}
