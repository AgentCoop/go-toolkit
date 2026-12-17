# Dependency injection

The package is a small explicit DI container. It uses typed factories rather than reflection over constructor
signatures or a global service locator.

```go
c := di.New()
err := di.Register[Logger](c, func(r di.Resolver) (Logger, error) {
    return NewLogger(), nil
})
// Handle err.
err = di.Register[Database](c, func(r di.Resolver) (Database, error) {
    logger, err := di.Resolve[Logger](r)
    if err != nil {
        return nil, err
    }
    return NewDatabase(logger)
}, di.RegisterOptions{}.WithLifecycle(di.Scoped))
// Handle err.
scope, err := c.NewScope()
// Handle err.
db, err := di.Resolve[Database](scope)
// Use db, handle err, and close scope then container.
```

- Default lifetime: Singleton (per container and registration).
- Scoped: one cached result per scope. Child caches are isolated by default;
  WithInheritedInstances shares the parent's effective cache deterministically.
- Transient: new result every resolution, caller owns it.
- Keys use the exact declared Go type and optional identifier. Register and
  ResolveNamed must use the same type and identifier.
- Duplicate registrations fail unless pre-resolution override is explicitly
  enabled. The first resolution attempt seals registration.
- Cached construction is single-flight, including failures and nil values.
  Failures are cached for the owning lifetime; transient failures are not.
- Scoped resolution requires a scope. Singleton factories cannot resolve
  scoped services, even indirectly through transient factories.
- Factories must use their supplied resolver synchronously, must not retain
  it, and must not bypass it by starting independent top-level resolutions.
  The container detects cycles within a resolution chain and among pending
  cached factories in concurrent resolution chains. User callbacks that block
  for unrelated reasons are not subject to automatic cancellation.
- RegisterWithCleanup accepts a typed cleanup callback for cached instances.
  No implicit io.Closer detection; transient resources are caller-owned.
  A factory returning an error is responsible for partial resource cleanup.
  A factory must not register the same resource for cleanup under multiple
  ownership keys unless the cleanup is safe to repeat.
- Close child scopes before their parents and all scopes before the container.
  Close returns ErrBusy while initialization is active, not a blocking wait.
  Cleanup executes in reverse successful construction completion order.
  Completed Close calls are idempotent and return the same joined errors.
  User callbacks must return; panics are converted to errors.
- ContextWithScope and ScopeFromContext are explicit transport helpers;
  attaching a scope does not create it or manage its lifetime.

Container and Scope are concurrency-safe for their documented operations.
Resolved services themselves are not made thread-safe by the container.
Do not copy a container or scope after use.

No automatic constructor injection, global registry, external runtime
dependencies, or background goroutines. The package is intended for
application composition rather than hot-path numerical code.
