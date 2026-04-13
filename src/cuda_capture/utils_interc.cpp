#include "intercept_temp.h"

int get_idx() {

	// Each client thread has a unique ID in the scheduler.
	// Based on the thread id that is captured, find the proper index

	#ifdef SYS_gettid
		pid_t tid = syscall(SYS_gettid);
	#else
	#error "SYS_gettid unavailable on this system"
	#endif


		int idx = -1;
		int clients = *num_total_clients;
		int num_tids = 2*clients+1;

		for (int i=0; i<num_tids; i++) {
			if (tid == thread_ids[i]) {
				idx = i%(clients+1);
				break;
			}
		}
		if (idx == -1) {
			// set threads for backward pass
			// In PyTorch training, a different thread is used for the backward pass
			for (int i=clients+1; i<num_tids; i++) {
				if (thread_ids[i] == 0) {
					thread_ids[i] = tid;
					idx = i%(clients+1);
				}
			}
		}

		// set per-thread affinity
		int offset = 1;
		if (clients==2) {
			// for compatibility with AE experiments
			offset = 4;
		}
		if (idx > -1 && !affinity_set[idx]) {
			cpu_set_t  mask;
			CPU_ZERO(&mask);
			CPU_SET(idx+offset, &mask);
			int result = sched_setaffinity(0, sizeof(mask), &mask);
			assert (result==0);
			affinity_set[idx] = true;
		}
		return idx;
}

void block(int idx, pthread_mutex_t** mutexes, queue<func_record>** kqueues) {
    int waited = 0;
    while (1) {
        pthread_mutex_lock(mutexes[idx]);
        volatile int sz = kqueues[idx]->size();
        pthread_mutex_unlock(mutexes[idx]);
        if (sz==0)
            break;
        waited++;
        if (waited == 50000000) {
            fprintf(stderr, "[STUCK] block() idx=%d waiting, queue sz=%d\n", idx, sz);
            waited = 0;
        }
    }
}
// Override dlsym to intercept PyTorch's runtime cuDNN symbol lookups.
// PyTorch uses dlopen+dlsym to load cuDNN, bypassing LD_PRELOAD.
// This redirect those lookups to our intercepted versions in libinttemp.so.

static void* (*real_dlsym_ptr)(void*, const char*) = NULL;

static void init_real_dlsym() {
    if (!real_dlsym_ptr) {
        real_dlsym_ptr = (void*(*)(void*, const char*))
            dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5");
			fprintf(stderr, "[INIT_DLSYM] real_dlsym_ptr=%p\n", real_dlsym_ptr); fflush(stderr);
    }
}

static void* get_our_sym(const char* name) {
    static void* self_handle = NULL;
    if (!self_handle) {
        Dl_info info;
        int ret = dladdr((void*)get_our_sym, &info);
        fprintf(stderr, "[SELF] dladdr=%d fname=%s\n", ret, ret?info.dli_fname:"N/A"); fflush(stderr);
        if (ret)
            self_handle = dlopen(info.dli_fname, RTLD_NOLOAD | RTLD_LAZY | RTLD_GLOBAL);
        fprintf(stderr, "[SELF] handle=%p\n", self_handle); fflush(stderr);
    }
    if (!self_handle) return NULL;
    void* fn = real_dlsym_ptr(self_handle, name);
    if (strncmp(name, "cudnn", 5) == 0)
        fprintf(stderr, "[SELF_SYM] %s=%p\n", name, fn); fflush(stderr);
    return fn;
}

extern "C" void* dlsym(void* handle, const char* symbol) {
    init_real_dlsym();
    if (handle == RTLD_NEXT || symbol == NULL)
        return real_dlsym_ptr(handle, symbol);
    if (symbol && strncmp(symbol, "cublas", 6) != 0) {
        void* fn = get_our_sym(symbol);
        if (fn) return fn;
    }
    return real_dlsym_ptr(handle, symbol);
}
