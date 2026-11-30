%x BRACES SERIES

%%

[ \t\n\r]+ ;
[_\p{L}][_\p{L}0-9.]*:[_\p{L}0-9.:]* <SERIES>"METRIC_IDENTIFIER"
[_\p{L}][_\p{L}0-9.:]* <SERIES>"IDENT"
\{ <BRACES>"LBRACE"

<BRACES>[ \t\n\r]+ ;
<BRACES>[_\p{L}][_\p{L}0-9.]* "IDENT_LABEL"
<BRACES>("([^"\\\n]|\\.)*"|'([^'\\\n]|\\.)*'|`[^`]*`) "STRING"
<BRACES>= "EQ"
<BRACES>, "COMMA"
<BRACES>\} <SERIES>"RBRACE"

<SERIES>[ \t]+ "SPACE"
<SERIES>\{ <BRACES>"LBRACE_AFTER_NAME"
<SERIES>x "TIMES"
<SERIES>_ "BLANK"
<SERIES>stale "STALE"
<SERIES>([0-9]+\.[0-9]+([eE][+\-]?[0-9]+)?|[0-9]+([eE][+\-]?[0-9]+)?|\.[0-9]+([eE][+\-]?[0-9]+)?|[Nn][Aa][Nn]|[Ii][Nn][Ff]) "NUMBER"
<SERIES>\+ "ADD"
<SERIES>- "SUB"
