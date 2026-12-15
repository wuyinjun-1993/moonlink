use crate::mvcc::{
    PgTupleMeta,
    RowId,
    TransactionId,
    VersionId,
    VersionMeta,
};

use std::fmt;

/// A physical version of a logical row.
///
/// `batch_id` and `row_offset` locate the row's user data in an Arrow batch.
/// The tuple metadata is stored alongside that location.
///
/// `closed_by` is an internal lifecycle marker for this Milestone 2
/// prototype. It records the transaction ID that closed this version
/// through an UPDATE or DELETE operation.
///
/// It is not a replacement for PostgreSQL's transaction-status machinery.
/// In particular, it does not establish whether the closing transaction
/// committed or aborted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VersionedRow {
    pub metadata: VersionMeta,

    /// Identifier of the Arrow batch containing this version's user data.
    pub batch_id: u64,

    /// Row index inside the Arrow batch.
    pub row_offset: usize,

    /// Transaction ID that closed this version, if any.
    pub closed_by: Option<TransactionId>,
}

impl VersionedRow {
    pub fn new(
        metadata: VersionMeta,
        batch_id: u64,
        row_offset: usize,
    ) -> Self {
        Self {
            metadata,
            batch_id,
            row_offset,
            closed_by: None,
        }
    }

    pub fn row_id(&self) -> RowId {
        self.metadata.row_id
    }

    pub fn version_id(&self) -> VersionId {
        self.metadata.version_id
    }

    pub fn tuple_meta(&self) -> &PgTupleMeta {
        &self.metadata.tuple
    }

    pub fn is_open(&self) -> bool {
        self.closed_by.is_none()
    }

    /// Close this version using the supplied transaction ID.
    ///
    /// This operation is intended for the simplified Milestone 2 update
    /// and delete model. The caller must ensure the transaction ID is valid.
    pub fn close(
        &mut self,
        transaction_id: TransactionId,
    ) -> Result<(), VersionedRowError> {
        if transaction_id == 0 {
            return Err(VersionedRowError::InvalidClosingTransactionId);
        }

        if self.closed_by.is_some() {
            return Err(VersionedRowError::AlreadyClosed {
                version_id: self.version_id(),
            });
        }

        self.metadata.tuple =
            self.metadata.tuple.with_xmax(transaction_id);

        self.closed_by = Some(transaction_id);

        Ok(())
    }
}

/// History for one logical row.
///
/// The versions are kept in insertion order. Old versions are not removed
/// when a new version is appended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogicalRow {
    pub row_id: RowId,
    pub versions: Vec<VersionedRow>,
}

impl LogicalRow {
    pub fn new(row_id: RowId) -> Self {
        Self {
            row_id,
            versions: Vec::new(),
        }
    }

    pub fn with_first_version(
        version: VersionedRow,
    ) -> Result<Self, VersionedRowError> {
        let row_id = version.row_id();
        let mut row = Self::new(row_id);
        row.append_version(version)?;
        Ok(row)
    }

    /// Append a new physical version.
    ///
    /// The version must belong to this logical row, and the previous
    /// version must already have been closed.
    pub fn append_version(
        &mut self,
        version: VersionedRow,
    ) -> Result<(), VersionedRowError> {
        if version.row_id() != self.row_id {
            return Err(VersionedRowError::RowIdMismatch {
                expected: self.row_id,
                actual: version.row_id(),
            });
        }

        if self
            .versions
            .iter()
            .any(|existing| existing.version_id() == version.version_id())
        {
            return Err(VersionedRowError::DuplicateVersionId {
                version_id: version.version_id(),
            });
        }

        if let Some(current) = self.current_version() {
            if current.is_open() {
                return Err(VersionedRowError::PreviousVersionStillOpen {
                    version_id: current.version_id(),
                });
            }
        }

        self.versions.push(version);
        Ok(())
    }

    /// Return the latest version, whether open or closed.
    pub fn latest_version(&self) -> Option<&VersionedRow> {
        self.versions.last()
    }

    /// Return the latest version mutably.
    pub fn latest_version_mut(&mut self) -> Option<&mut VersionedRow> {
        self.versions.last_mut()
    }

    /// Return the current open version, if one exists.
    pub fn current_version(&self) -> Option<&VersionedRow> {
        self.versions.iter().rev().find(|version| version.is_open())
    }

    /// Return the current open version mutably, if one exists.
    pub fn current_version_mut(&mut self) -> Option<&mut VersionedRow> {
        self.versions
            .iter_mut()
            .rev()
            .find(|version| version.is_open())
    }

    pub fn version_count(&self) -> usize {
        self.versions.len()
    }

    pub fn is_deleted_in_prototype(&self) -> bool {
        !self.versions.is_empty() && self.current_version().is_none()
    }

    pub fn versions(&self) -> &[VersionedRow] {
        &self.versions
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VersionedRowError {
    InvalidClosingTransactionId,
    AlreadyClosed {
        version_id: VersionId,
    },
    RowIdMismatch {
        expected: RowId,
        actual: RowId,
    },
    DuplicateVersionId {
        version_id: VersionId,
    },
    PreviousVersionStillOpen {
        version_id: VersionId,
    },
}

impl fmt::Display for VersionedRowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidClosingTransactionId => {
                write!(f, "closing transaction ID must not be zero")
            }
            Self::AlreadyClosed { version_id } => {
                write!(f, "version {version_id} is already closed")
            }
            Self::RowIdMismatch { expected, actual } => {
                write!(
                    f,
                    "row ID mismatch: expected {expected}, got {actual}"
                )
            }
            Self::DuplicateVersionId { version_id } => {
                write!(f, "duplicate version ID {version_id}")
            }
            Self::PreviousVersionStillOpen { version_id } => {
                write!(
                    f,
                    "cannot append a version while previous version \
                     {version_id} is still open"
                )
            }
        }
    }
}

impl std::error::Error for VersionedRowError {}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_version(
        row_id: RowId,
        version_id: VersionId,
        xmin: u32,
    ) -> VersionedRow {
        let tuple = PgTupleMeta::new_insert(xmin, 1, 1);

        VersionedRow::new(
            VersionMeta::new(row_id, version_id, tuple),
            1,
            0,
        )
    }

    #[test]
    fn logical_row_keeps_multiple_versions() {
        let row_id = RowId::new(1);
        let mut row = LogicalRow::new(row_id);

        let first = make_version(
            row_id,
            VersionId::new(1),
            100,
        );

        row.append_version(first).unwrap();

        row.current_version_mut()
            .unwrap()
            .close(200)
            .unwrap();

        let second = make_version(
            row_id,
            VersionId::new(2),
            200,
        );

        row.append_version(second).unwrap();

        assert_eq!(row.version_count(), 2);
        assert_eq!(
            row.versions()[0].metadata.tuple.xmax,
            200
        );
        assert_eq!(
            row.current_version().unwrap().version_id(),
            VersionId::new(2)
        );
    }

    #[test]
    fn cannot_append_while_previous_version_is_open() {
        let row_id = RowId::new(1);
        let mut row = LogicalRow::new(row_id);

        row.append_version(make_version(
            row_id,
            VersionId::new(1),
            100,
        ))
        .unwrap();

        let result = row.append_version(make_version(
            row_id,
            VersionId::new(2),
            200,
        ));

        assert!(matches!(
            result,
            Err(VersionedRowError::PreviousVersionStillOpen { .. })
        ));
    }
}