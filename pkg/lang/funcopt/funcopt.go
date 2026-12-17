package funcopt

type options struct {
	opts []Option
}

func (o options) Apply(target any) {
	for _, v := range o.opts {
		v(target)
	}
}
