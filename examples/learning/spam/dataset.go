package main

import (
	"bufio"
	"bytes"
	_ "embed"
	"fmt"
	"io"
	"os"
	"strings"
)

//go:embed data/demo.tsv
var demoCorpus []byte

type message struct {
	Text  string
	Label int
}
type corpusInfo struct{ Records, Duplicates, Conflicts int }

func loadMessages(path string) ([]message, corpusInfo, error) {
	if path == "" {
		return parseMessages(bytes.NewReader(demoCorpus))
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, corpusInfo{}, err
	}
	defer f.Close()
	return parseMessages(f)
}

// Parse a UCI-style TSV. Remove case/whitespace-normalized duplicate groups
// before splitting. Groups with contradictory labels are excluded entirely.
func parseMessages(r io.Reader) ([]message, corpusInfo, error) {
	scanner := bufio.NewScanner(r)
	scanner.Buffer(make([]byte, 4096), 256*1024)
	type group struct {
		m        message
		count    int
		conflict bool
	}
	index := map[string]int{}
	var groups []group
	var info corpusInfo
	for line := 1; scanner.Scan(); line++ {
		raw := scanner.Text()
		if line == 1 {
			raw = strings.TrimPrefix(raw, "\ufeff")
		}
		if strings.TrimSpace(raw) == "" {
			continue
		}
		label, body, ok := strings.Cut(raw, "\t")
		body = strings.TrimSpace(body)
		if !ok || body == "" {
			return nil, info, fmt.Errorf("line %d: expected ham/spam followed by a tab and message", line)
		}
		var y int
		switch strings.ToLower(strings.TrimSpace(label)) {
		case "ham":
			y = 0
		case "spam":
			y = 1
		default:
			return nil, info, fmt.Errorf("line %d: invalid label", line)
		}
		info.Records++
		if info.Records > 100000 {
			return nil, info, fmt.Errorf("dataset exceeds 100000 messages")
		}
		key := strings.ToLower(strings.Join(strings.Fields(body), " "))
		if i, found := index[key]; found {
			g := &groups[i]
			g.count++
			g.conflict = g.conflict || g.m.Label != y
			continue
		}
		index[key] = len(groups)
		groups = append(groups, group{m: message{body, y}, count: 1})
	}
	if err := scanner.Err(); err != nil {
		return nil, info, err
	}
	out := make([]message, 0, len(groups))
	for _, g := range groups {
		if g.conflict {
			info.Conflicts += g.count
			continue
		}
		info.Duplicates += g.count - 1
		out = append(out, g.m)
	}
	if len(out) == 0 {
		return nil, info, fmt.Errorf("empty dataset")
	}
	return out, info, nil
}
