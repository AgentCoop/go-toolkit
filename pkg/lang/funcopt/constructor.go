package funcopt

func New(opts []Option) Interface {
	return options{opts: opts}
}
