//! How deep the tree of a query can get, read off its tokens.
//!
//! Upstream has no such limit: a goroutine's stack grows to 1 GB. A Rust
//! thread's stack does not grow, and everything that walks an [`Expr`]
//! recurses once per level, its derived `Drop` included, so a query of a
//! few hundred kilobytes would abort the process. The check therefore runs
//! before the grammar builds a node: a tree too deep to walk is also too
//! deep to free, and a syntax error frees the part built so far.
//!
//! [`Expr`]: crate::ast::Expr

/// The nesting a query may have. See [`nesting`] for what counts.
///
/// Low enough that dropping, cloning or printing the tree stays far from
/// the end of a 2 MiB thread stack in a debug build.
pub(crate) const MAX_NESTING: usize = 1_000;

/// What a token does to the nesting of the expression around it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Token {
    /// An opening parenthesis or brace.
    Open,
    /// An opening bracket that is also a node above what precedes it.
    Postfix,
    Close,
    /// Separates siblings, which do not nest in each other.
    Comma,
    /// A unary or binary operator, a node above its operands.
    Operator,
    /// Anything that adds no level.
    Other,
}

/// One pair of brackets, or the whole query.
#[derive(Default)]
struct Level {
    /// The deepest sibling before the last comma.
    before: usize,
    /// The deepest bracket since the last comma.
    inner: usize,
    /// Operators since the last comma.
    operators: usize,
}

impl Level {
    fn depth(&self) -> usize {
        self.before.max(self.inner + self.operators)
    }
}

/// An upper bound on the levels of the tree `tokens` parse to, or `None`
/// once more than `max` brackets are open.
///
/// Exact for a chain of one operator, where each operator is a level above
/// the one before it. Without looking at precedence it also counts
/// `a * b + c * d` as three levels where the tree has two, so the bound can
/// only be too high.
pub(crate) fn nesting(tokens: impl Iterator<Item = Token>, max: usize) -> Option<usize> {
    let mut levels = vec![Level::default()];
    let close = |levels: &mut Vec<Level>| {
        // The query's own level stays: a stray `)` is a syntax error, and
        // the grammar reports it.
        if levels.len() > 1 {
            let depth = levels.pop().map_or(0, |level| level.depth());
            if let Some(outer) = levels.last_mut() {
                outer.inner = outer.inner.max(depth + 1);
            }
        }
    };
    for token in tokens {
        if levels.len() > max && matches!(token, Token::Open | Token::Postfix) {
            return None;
        }
        let level = levels.last_mut().expect("the query's own level stays");
        match token {
            Token::Open => levels.push(Level::default()),
            Token::Postfix => {
                level.operators += 1;
                levels.push(Level::default());
            }
            Token::Close => close(&mut levels),
            Token::Comma => {
                *level = Level {
                    before: level.depth(),
                    ..Level::default()
                }
            }
            Token::Operator => level.operators += 1,
            Token::Other => {}
        }
    }
    // An unclosed bracket is a syntax error, but what is inside it is built
    // before the grammar finds out.
    while levels.len() > 1 {
        close(&mut levels);
    }
    levels.first().map(Level::depth)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One character per token, `+` for any operator.
    fn of(tokens: &str) -> Option<usize> {
        let tokens = tokens.chars().map(|c| match c {
            '(' => Token::Open,
            '[' => Token::Postfix,
            ')' | ']' => Token::Close,
            ',' => Token::Comma,
            '+' => Token::Operator,
            _ => Token::Other,
        });
        nesting(tokens, 4)
    }

    #[test]
    fn nesting_adds_brackets_and_chained_operators() {
        assert_eq!(of("x"), Some(0));
        assert_eq!(of("(x)"), Some(1));
        assert_eq!(of("x+x+x"), Some(2));
        assert_eq!(of("((x))+x"), Some(3));
        assert_eq!(of("x+((x))"), Some(3));
        assert_eq!(of("x[d][d]"), Some(3));
    }

    #[test]
    fn siblings_do_not_add_up() {
        assert_eq!(of("f(x+x,x+x,x)"), Some(2));
        assert_eq!(of("f((x),x+x+x,x)"), Some(3));
        assert_eq!(of("(x)+(x)"), Some(2));
    }

    #[test]
    fn unbalanced_brackets_are_counted() {
        assert_eq!(of("(x+x+x"), Some(3));
        assert_eq!(of(")))x+x"), Some(1));
        assert_eq!(of("(((("), Some(4));
        assert_eq!(of("((((("), None);
    }
}
