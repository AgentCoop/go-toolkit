package di

import (
	"fmt"
	"strings"
)

type resolution struct {
	container *Container
	scope     *Scope
	path      []Key
	singleton bool           // true if any ancestor is a singleton
	owner     *instanceEntry // closest cached ancestor under construction
}

// factoryResolver is valid only for the duration of a factory call. Its
// active/busy flags are protected by Container.mu.
type factoryResolver struct {
	state  resolution
	active bool
	busy   bool
}

func (c *Container) resolveRoot(s *Scope, key Key) (any, error) {
	c.mu.Lock()
	err := c.beginLocked(s)
	c.mu.Unlock()
	if err != nil {
		return nil, err
	}
	defer c.end(s)
	return (resolution{container: c, scope: s}).resolve(key)
}

func (r *factoryResolver) Resolve(key Key) (any, error) {
	c := r.state.container
	c.mu.Lock()
	if !r.active {
		c.mu.Unlock()
		return nil, ErrResolverExpired
	}
	if r.busy {
		c.mu.Unlock()
		return nil, ErrBusy
	}
	if err := c.beginLocked(r.state.scope); err != nil {
		c.mu.Unlock()
		return nil, err
	}
	r.busy = true
	c.mu.Unlock()
	defer func() {
		c.mu.Lock()
		r.busy = false
		c.mu.Unlock()
		c.end(r.state.scope)
	}()
	return r.state.resolve(key)
}

func (r resolution) resolve(key Key) (any, error) {
	c := r.container
	for _, k := range r.path {
		if k == key {
			return nil, cycleError(append(append([]Key(nil), r.path...), key))
		}
	}
	c.mu.Lock()
	p := c.providers[key]
	if p == nil {
		c.mu.Unlock()
		return nil, fmt.Errorf("%w: %s", ErrNotRegistered, key)
	}
	if p.lifecycle == Scoped {
		if r.singleton {
			c.mu.Unlock()
			return nil, fmt.Errorf("%w: %s", ErrCaptiveDependency, key)
		}
		if r.scope == nil {
			c.mu.Unlock()
			return nil, fmt.Errorf("%w: %s", ErrScopeRequired, key)
		}
	}
	next := r
	next.path = append(append([]Key(nil), r.path...), key)
	next.singleton = r.singleton || p.lifecycle == Singleton
	if p.lifecycle == Transient {
		c.mu.Unlock()
		return next.construct(p)
	}

	var cache *map[*provider]*instanceEntry
	var ownerScope *Scope
	if p.lifecycle == Singleton {
		cache = &c.instances
		// Singleton factories cannot acquire any scoped service, including through
		// transient dependencies. Do not retain the caller's scope.
		next.scope = nil
	} else {
		ownerScope = r.scope.owner
		cache = &ownerScope.instances
		// Inherited services are constructed in the cache owner's context.
		next.scope = ownerScope
	}
	e := (*cache)[p]
	if e != nil && e.done {
		v, err := e.value, e.err
		c.mu.Unlock()
		return v, err
	}
	fresh := e == nil
	if fresh {
		e = &instanceEntry{key: key, ready: make(chan struct{})}
	}
	// Record dependencies between pending cached initializations, including
	// nested fresh entries. Check the wait graph before blocking.
	if r.owner != nil {
		if path := c.waitPath(e, r.owner); path != nil {
			keys := []Key{r.owner.key}
			for _, entry := range path {
				keys = append(keys, entry.key)
			}
			c.mu.Unlock()
			return nil, cycleError(keys)
		}
		c.addWait(r.owner, e)
	}
	if fresh {
		if *cache == nil {
			*cache = make(map[*provider]*instanceEntry)
		}
		(*cache)[p] = e
	}
	c.mu.Unlock()
	if r.owner != nil {
		defer c.removeWait(r.owner, e)
	}
	if !fresh {
		<-e.ready
		return e.value, e.err
	}
	next.owner = e
	// Publish even if the factory exits its goroutine without returning.
	completed := false
	var v any
	var err error
	defer func() {
		if !completed {
			err = fmt.Errorf("%w: %s", ErrFactoryAborted, key)
		}
		c.mu.Lock()
		e.value, e.err, e.done = v, err, true
		if err == nil && p.cleanup != nil {
			action := cleanupAction{key: key, run: func() error { return p.cleanup(v) }}
			if ownerScope == nil {
				c.cleanups = append(c.cleanups, action)
			} else {
				ownerScope.cleanups = append(ownerScope.cleanups, action)
			}
		}
		close(e.ready)
		c.mu.Unlock()
	}()
	v, err = next.construct(p)
	completed = true
	return v, err
}

func (r resolution) construct(p *provider) (v any, err error) {
	resolver := &factoryResolver{state: r, active: true}
	defer func() {
		r.container.mu.Lock()
		resolver.active = false
		r.container.mu.Unlock()
		if panicValue := recover(); panicValue != nil {
			v = nil
			err = fmt.Errorf("%w: %s: %v", ErrFactoryPanic, p.key, panicValue)
		}
	}()
	v, err = p.factory(resolver)
	if err != nil {
		return nil, fmt.Errorf("construct %s: %w", p.key, err)
	}
	return v, nil
}

func cycleError(path []Key) error {
	names := make([]string, len(path))
	for i, k := range path {
		names[i] = k.String()
	}
	return fmt.Errorf("%w: %s", ErrCycle, strings.Join(names, " -> "))
}

// waitPath searches for a path among pending initialization entries.
// The caller holds Container.mu.
func (c *Container) waitPath(from, to *instanceEntry) []*instanceEntry {
	if from == to {
		return []*instanceEntry{from}
	}
	seen := map[*instanceEntry]bool{from: true}
	parent := make(map[*instanceEntry]*instanceEntry)
	queue := []*instanceEntry{from}
	for head := 0; head < len(queue); head++ {
		n := queue[head]
		for child := range c.waits[n] {
			if child.done || seen[child] {
				continue
			}
			seen[child] = true
			parent[child] = n
			if child == to {
				path := []*instanceEntry{to}
				for path[len(path)-1] != from {
					path = append(path, parent[path[len(path)-1]])
				}
				for i, j := 0, len(path)-1; i < j; i, j = i+1, j-1 {
					path[i], path[j] = path[j], path[i]
				}
				return path
			}
			queue = append(queue, child)
		}
	}
	return nil
}

func (c *Container) addWait(from, to *instanceEntry) {
	if c.waits == nil {
		c.waits = make(map[*instanceEntry]map[*instanceEntry]int)
	}
	if c.waits[from] == nil {
		c.waits[from] = make(map[*instanceEntry]int)
	}
	c.waits[from][to]++
}
func (c *Container) removeWait(from, to *instanceEntry) {
	c.mu.Lock()
	defer c.mu.Unlock()
	edges := c.waits[from]
	if edges[to] <= 1 {
		delete(edges, to)
	} else {
		edges[to]--
	}
	if len(edges) == 0 {
		delete(c.waits, from)
	}
}
