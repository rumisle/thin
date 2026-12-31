//! Diagnostics: what a check found, at which source lines, and what to do.

/// Where the author wrote something: an index into the recorder's location
/// table, 0 for nowhere.
pub type Loc = u32;

/// The exception class a diagnostic is raised as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// An instruction no form of the target takes.
    Form,
    /// Control flow, waits, SCC, EXEC or dead writes.
    Schedule,
    /// Register assignment.
    Assign,
    /// Value ranges.
    Range,
    /// LDS.
    Mem,
    /// A code object, or a launch of it.
    Launch,
    /// What a run did.
    Run,
}

/// A source line and what happens there.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Label {
    /// The line.
    pub loc: Loc,
    /// What happens there; empty for none.
    pub text: String,
}

/// One finding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Diag {
    /// Its exception class.
    pub kind: Kind,
    /// Its stable name, as `missing-wait`.
    pub code: &'static str,
    /// One line: what is wrong.
    pub message: String,
    /// The line it is about, then the lines that explain it.
    pub labels: Vec<Label>,
    /// Facts that need no line.
    pub notes: Vec<String>,
    /// What to write instead.
    pub help: Vec<String>,
}

impl Diag {
    /// A finding at `loc`.
    pub fn new(kind: Kind, code: &'static str, loc: Loc, message: impl Into<String>) -> Diag {
        Diag {
            kind,
            code,
            message: message.into(),
            labels: vec![Label {
                loc,
                text: String::new(),
            }],
            notes: Vec::new(),
            help: Vec::new(),
        }
    }

    /// The text under the primary line.
    pub fn here(mut self, text: impl Into<String>) -> Diag {
        self.labels[0].text = text.into();
        self
    }

    /// Another line and what happens there.
    pub fn label(mut self, loc: Loc, text: impl Into<String>) -> Diag {
        self.labels.push(Label {
            loc,
            text: text.into(),
        });
        self
    }

    /// A fact.
    pub fn note(mut self, text: impl Into<String>) -> Diag {
        self.notes.push(text.into());
        self
    }

    /// A way out.
    pub fn help(mut self, text: impl Into<String>) -> Diag {
        self.help.push(text.into());
        self
    }
}
