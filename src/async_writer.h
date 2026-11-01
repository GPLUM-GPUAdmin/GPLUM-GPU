#pragma once
// Background writer for per-step collision records.
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#ifdef __linux__
#include <sched.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

template <class Trec>
class AsyncRecordWriter {
    enum Cmd { WRITE, OPEN, CLOSE };
    struct Item {
        Cmd cmd;
        std::string name;
        bool append;
        std::vector<Trec> rec;
    };
    std::deque<Item> queue_;
    std::mutex mtx_;
    std::condition_variable cv_, cv_space_;
    std::thread worker_;
    bool stop_ = false;
    bool started_ = false;
    std::ofstream fp_;
    static constexpr size_t QUEUE_MAX = 64;   // steps buffered before the main thread waits

    static bool bindRequested() {
        const char * e = std::getenv("GPLUM_WRITER_BIND");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }

#ifdef __linux__
    cpu_set_t worker_set_;
    bool      have_worker_set_ = false;
    void computeWorkerSet() {
        cpu_set_t me;  CPU_ZERO(&me);
        if ( sched_getaffinity(0, sizeof(me), &me) != 0 ) return;
        cpu_set_t all = me;
#ifdef _OPENMP
#pragma omp parallel
        {
            cpu_set_t s; CPU_ZERO(&s);
            if ( sched_getaffinity(0, sizeof(s), &s) == 0 ) {
#pragma omp critical (async_writer_affinity)
                CPU_OR(&all, &all, &s);
            }
        }
#endif
        cpu_set_t rest; CPU_ZERO(&rest);
        for ( int c=0; c<CPU_SETSIZE; c++ )
            if ( CPU_ISSET(c, &all) && !CPU_ISSET(c, &me) ) CPU_SET(c, &rest);
        worker_set_ = ( CPU_COUNT(&rest) > 0 ) ? rest : all;
        have_worker_set_ = ( CPU_COUNT(&worker_set_) > 0 );
    }
    static std::string coreList(const cpu_set_t & s) {
        std::ostringstream os;
        int first = -1, prev = -2;   // prev = -2: core 0 must not look contiguous with "nothing yet"
        auto flush = [&]() {
            if ( first < 0 ) return;
            if ( os.tellp() > 0 ) os << ",";
            if ( first == prev ) os << first; else os << first << "-" << prev;
        };
        for ( int c=0; c<CPU_SETSIZE; c++ ) {
            if ( !CPU_ISSET(c, &s) ) continue;
            if ( prev == c-1 ) { prev = c; continue; }
            flush(); first = prev = c;
        }
        flush();
        return os.str();
    }
    void bindWorker() {
        const bool bind = bindRequested() && have_worker_set_;
        int rc = 0;
        if ( bind ) rc = sched_setaffinity(0, sizeof(worker_set_), &worker_set_);
        cpu_set_t now; CPU_ZERO(&now);
        sched_getaffinity(0, sizeof(now), &now);
        std::ostringstream os;
        os << "AsyncRecordWriter: worker thread on cores {" << coreList(now) << "}"
           << ( bind ? " (GPLUM_WRITER_BIND)" : " (inherited; set GPLUM_WRITER_BIND=1 to bind elsewhere)" )
           << ( rc == 0 ? "" : " (sched_setaffinity failed; inherited set kept)" ) << std::endl;
        std::cout << os.str();
    }
#else
    void computeWorkerSet() {}
    void bindWorker() {}
#endif

    void run() {
        bindWorker();
        for (;;) {
            Item it;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_.wait(lk, [&]{ return stop_ || !queue_.empty(); });
                if ( queue_.empty() ) return;        // stop_ and nothing left
                it = std::move(queue_.front());
                queue_.pop_front();
                cv_space_.notify_all();
            }
            if ( it.cmd == OPEN ) {
                if ( fp_.is_open() ) fp_.close();
                fp_.open(it.name.c_str(), it.append ? std::ios::app : std::ios::out);
            } else if ( it.cmd == CLOSE ) {
                if ( fp_.is_open() ) fp_.close();
            } else {
                for ( const Trec & r : it.rec ) r.write2File(fp_);
            }
        }
    }
    void push(Item && it) {
        std::unique_lock<std::mutex> lk(mtx_);
        if ( !started_ ) {
            if ( bindRequested() ) computeWorkerSet();   // from the creating thread, before the worker exists
            worker_ = std::thread(&AsyncRecordWriter::run, this);
            started_ = true;
        }
        cv_space_.wait(lk, [&]{ return queue_.size() < QUEUE_MAX; });
        queue_.push_back(std::move(it));
        cv_.notify_one();
    }
public:
    AsyncRecordWriter() {}
    ~AsyncRecordWriter() { finish(); }
    AsyncRecordWriter(const AsyncRecordWriter &) = delete;
    AsyncRecordWriter & operator=(const AsyncRecordWriter &) = delete;

    void open(const char * name, const bool append) { push(Item{OPEN, name, append, {}}); }
    void close() { push(Item{CLOSE, "", false, {}}); }
    void write(const std::vector<Trec> & rec, const size_t n) {
        if ( n == 0 ) return;
        push(Item{WRITE, "", false, std::vector<Trec>(rec.begin(), rec.begin() + n)});
    }
    // Wait until everything queued so far is on disk and stop the worker.
    void finish() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if ( !started_ ) return;
            stop_ = true;
        }
        cv_.notify_all();
        worker_.join();
        started_ = false;
        stop_ = false;
        if ( fp_.is_open() ) fp_.close();
    }
};
