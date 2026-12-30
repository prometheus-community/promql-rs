%x BRACES

%%
[ \t\n\r]+ ;
#[^\n]* ;
[0-9]+(ms|[smhdwy])([0-9]+(ms|[smhdwy]))* "DURATION"
(0[xX]_?[0-9a-fA-F]+(_[0-9a-fA-F]+)*|[0-9]+\.[0-9]*([eE][+\-]?[0-9]+)?|[0-9]+([eE][+\-]?[0-9]+)?|\.[0-9]+([eE][+\-]?[0-9]+)?) "NUMBER"
("([^"\\\n]|\\.)*"|'([^'\\\n]|\\.)*'|`[^`]*`) "STRING"
[_\p{L}][_\p{L}0-9.:]* "WORD"
== "EQLC"
!= "NEQ"
!~ "NEQ_REGEX"
=~ "EQL_REGEX"
= "EQ"
\<= "LTE"
\< "LSS"
\>= "GTE"
\> "GTR"
\+ "ADD"
- "SUB"
\* "MUL"
/ "DIV"
% "MOD"
\^ "POW"
@ "AT"
\( "LPAREN"
\) "RPAREN"
\{ <BRACES>"LBRACE"
\[ "LBRACKET"
\] "RBRACKET"
, "COMMA"
: "COLON"
; "SEMICOLON"

<BRACES>[ \t\n\r]+ ;
<BRACES>#[^\n]* ;
<BRACES>("([^"\\\n]|\\.)*"|'([^'\\\n]|\\.)*'|`[^`]*`) "BRACE_STRING"
<BRACES>[_\p{L}][_\p{L}0-9.]* "BRACE_IDENT"
<BRACES>!= "BRACE_NEQ"
<BRACES>!~ "BRACE_NEQ_REGEX"
<BRACES>=~ "BRACE_EQL_REGEX"
<BRACES>= "BRACE_EQ"
<BRACES>, "BRACE_COMMA"
<BRACES>\} <INITIAL>"RBRACE"
