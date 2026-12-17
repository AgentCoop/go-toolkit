package funcopt

type Option func(any)

type Interface interface {
	Apply(any)
}
