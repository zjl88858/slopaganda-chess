package parallel

import (
	"sync"
	"sync/atomic"
)

const MaxThreads = 256

// For runs independent, indexed jobs. The caller is one of the workers.
// Returning is a barrier: results can then be reduced in index order.
func For(n, threads int, job func(int)) {
	workers := min(n, threads)
	if workers <= 1 {
		for i := 0; i < n; i++ {
			job(i)
		}
		return
	}
	var next atomic.Int64
	work := func() {
		for {
			i := int(next.Add(1)) - 1
			if i >= n {
				return
			}
			job(i)
		}
	}
	var wg sync.WaitGroup
	wg.Add(workers - 1)
	for i := 1; i < workers; i++ {
		go func() { defer wg.Done(); work() }()
	}
	work()
	wg.Wait()
}
