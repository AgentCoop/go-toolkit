package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"

	"go-toolkit/algo/learning/feature/text"
	"go-toolkit/algo/learning/nn/checkpoint"
	"go-toolkit/compute"
)

const artifactVersion = 1
const maxArtifactBytes = 64 << 20

type artifact struct {
	Version    int                 `json:"version"`
	Hidden     int                 `json:"hidden"`
	Vectorizer text.Snapshot       `json:"vectorizer"`
	Network    checkpoint.Snapshot `json:"network"`
}

// Save model weights and feature vocabulary as one portable JSON document.
// Exclusive create protects any existing model from accidental replacement.
func saveModel(ctx context.Context, path string, m *classifier) (err error) {
	snap, err := checkpoint.Capture(ctx, m.net, nil)
	if err != nil {
		return err
	}
	a := artifact{artifactVersion, m.hidden, m.features.Snapshot(), snap}
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
	if err != nil {
		return err
	}
	defer func() {
		err = errors.Join(err, f.Close())
		if err != nil {
			err = errors.Join(err, os.Remove(path))
		}
	}()
	return json.NewEncoder(f).Encode(a)
}
func loadModel(ctx context.Context, e *compute.Execution, path string) (*classifier, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() || info.Size() > maxArtifactBytes {
		return nil, fmt.Errorf("model must be a regular file no larger than %d bytes", maxArtifactBytes)
	}
	d := json.NewDecoder(io.LimitReader(f, maxArtifactBytes+1))
	d.DisallowUnknownFields()
	var a artifact
	if err = d.Decode(&a); err != nil {
		return nil, err
	}
	var extra any
	if err = d.Decode(&extra); err != io.EOF {
		return nil, fmt.Errorf("expected exactly one model document")
	}
	if a.Version != artifactVersion || a.Hidden < 0 || a.Hidden > maxHidden || len(a.Vectorizer.Terms) > maxFeatures {
		return nil, fmt.Errorf("unsupported model artifact")
	}
	v, err := text.Restore(a.Vectorizer)
	if err != nil {
		return nil, err
	}
	if a.Network.Input != v.Len() || a.Network.Output != 1 {
		return nil, fmt.Errorf("checkpoint and vocabulary dimensions differ")
	}
	m, err := makeNetwork(ctx, e, v.Len(), a.Hidden, 0)
	if err != nil {
		return nil, err
	}
	if err = a.Network.Apply(ctx, m, nil); err != nil {
		return nil, errors.Join(err, m.Close())
	}
	return &classifier{features: v, net: m, hidden: a.Hidden}, nil
}
