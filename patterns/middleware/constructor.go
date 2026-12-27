package middleware

// New creates a middleware pipeline. A server executes requests in forward
// dependency order and responses in reverse order. A client does the opposite.
// The zero value of Middleware is also usable and behaves as a server.
func New[P any, K comparable](isServer bool) *Middleware[P, K] {
	return &Middleware[P, K]{client: !isServer}
}
