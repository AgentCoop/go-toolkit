// Package uid provides concurrent integer counters, sparse allocations of
// unique nonzero integer IDs, and 128-bit UUIDs.
//
// Counters provide sequences, not lifetime uniqueness. Pools ensure uniqueness
// among active allocations in one allocator. Generation-aware leases protect
// local lifetimes against stale releases. UUIDs provide probabilistic uniqueness
// across processes without coordination.
package uid
