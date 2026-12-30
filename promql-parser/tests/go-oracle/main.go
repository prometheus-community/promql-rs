// Command go-oracle answers for upstream Prometheus in the differential
// property of promql-parser/tests/properties.rs: for each JSON string read
// from stdin, one line of JSON with whether Go's ParseExpr accepts it and
// what Go's String() prints. The parser options match ParserOptions::all();
// names print quoted, as String() does by default.
//
// Build it once, outside CI, and point the test at the binary:
//
//	go build -C promql-parser/tests/go-oracle -o /tmp/go-oracle .
//	PROMQL_GO_ORACLE=/tmp/go-oracle cargo test -p promql-parser --test properties
package main

import (
	"bufio"
	"encoding/json"
	"os"

	"github.com/prometheus/prometheus/promql/parser"
)

type answer struct {
	OK      bool   `json:"ok"`
	Printed string `json:"printed"`
	Error   string `json:"error"`
}

func main() {
	p := parser.NewParser(parser.Options{
		EnableExperimentalFunctions: true,
		EnableBinopFillModifiers:    true,
	})
	in := bufio.NewScanner(os.Stdin)
	in.Buffer(make([]byte, 1<<20), 1<<20)
	out := json.NewEncoder(os.Stdout)
	for in.Scan() {
		var query string
		if err := json.Unmarshal(in.Bytes(), &query); err != nil {
			panic(err)
		}
		var a answer
		expr, err := p.ParseExpr(query)
		if err != nil {
			a.Error = err.Error()
		} else {
			a.OK, a.Printed = true, expr.String()
		}
		if err := out.Encode(a); err != nil {
			panic(err)
		}
	}
}
