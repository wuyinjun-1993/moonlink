use crate::mvcc::{
    PgTupleMeta,
    RowId,
    TransactionId,
    VersionId,
    VersionMeta,
    INVALID_TRANSACTION_ID,
};

use crate::versioned_row::{
    LogicalRow,
    VersionedRow,
    VersionedRowError,
};

use std::collections::{HashMap, HashSet};
use std::fmt;

/// In-memory directory for versioned rows.
///
/// The store tracks:
/// - Logical row identity.
/// - All physical versions of each logical row.
/// - Arrow batch and row-offset locations.
/// - The PostgreSQL tuple metadata associated with each version.
///
/// It does not store user-column values itself.
///
/// This prototype is not durable. It is not a transaction manager, and it
/// does not provide PostgreSQL snapshot visibility or crash recovery.
#[derive(Debug, Default)]
pub struct VersionStore {
    rows: HashMap<RowId, LogicalRow>,
    version_to_row: HashMap<VersionId, RowId>,
    next_version_id: u64,
}

impl VersionStore {
    pub fn new() -> Self {
        Self {
            rows: HashMap::new(),
            version_to_row: HashMap::new(),
            next_version_id: 1,
        }
    }

    /// Insert the first physical version of a logical row.
    ///
    /// The logical RowId is supplied by the caller. The strategy for
    /// generating stable RowIds must be chosen when integrating with the
    /// native TableAM or CDC path.
    pub fn insert(
        &mut self,
        row_id: RowId,
        batch_id: u64,
        row_offset: usize,
        tuple: PgTupleMeta,
    ) -> Result<VersionId, VersionStoreError> {
        if self.rows.contains_key(&row_id) {
            return Err(VersionStoreError::RowAlreadyExists(row_id));
        }

        if tuple.xmin == INVALID_TRANSACTION_ID {
            return Err(VersionStoreError::InvalidInsertXmin);
        }

        let version_id = self.allocate_version_id()?;

        let metadata = VersionMeta::new(
            row_id,
            version_id,
            tuple,
        );

        let version = VersionedRow::new(
            metadata,
            batch_id,
            row_offset,
        );

        let logical_row =
            LogicalRow::with_first_version(version)?;

        self.rows.insert(row_id, logical_row);
        self.version_to_row.insert(version_id, row_id);

        Ok(version_id)
    }

    /// Append a new physical version for an existing logical row.
    ///
    /// The old version is retained and closed by setting its xmax and
    /// `closed_by` fields. The new version receives a fresh VersionId.
    ///
    /// `new_tuple.xmin` must equal `updating_transaction_id` in this
    /// simplified model.
    ///
    /// This operation is an in-memory logical mutation. It does not
    /// implement PostgreSQL commit/abort semantics.
    pub fn update(
        &mut self,
        row_id: RowId,
        expected_current_version: VersionId,
        updating_transaction_id: TransactionId,
        new_batch_id: u64,
        new_row_offset: usize,
        new_tuple: PgTupleMeta,
    ) -> Result<VersionId, VersionStoreError> {
        if updating_transaction_id == INVALID_TRANSACTION_ID {
            return Err(VersionStoreError::InvalidTransactionId);
        }

        if new_tuple.xmin != updating_transaction_id {
            return Err(VersionStoreError::NewVersionXminMismatch {
                expected: updating_transaction_id,
                actual: new_tuple.xmin,
            });
        }

        let logical_row = self
            .rows
            .get(&row_id)
            .ok_or(VersionStoreError::RowNotFound(row_id))?;

        let current = logical_row
            .current_version()
            .ok_or(VersionStoreError::NoOpenVersion(row_id))?;

        if current.version_id() != expected_current_version {
            return Err(VersionStoreError::CurrentVersionMismatch {
                row_id,
                expected: expected_current_version,
                actual: current.version_id(),
            });
        }

        let version_id = self.peek_next_version_id()?;

        // Construct the new version before changing the old one.
        let new_version = VersionedRow::new(
            VersionMeta::new(row_id, version_id, new_tuple),
            new_batch_id,
            new_row_offset,
        );

        // All preconditions have been checked. Apply the mutation.
        let logical_row = self
            .rows
            .get_mut(&row_id)
            .expect("row was validated above");

        let old_version = logical_row
            .current_version_mut()
            .expect("current version was validated above");

        old_version.close(updating_transaction_id)?;

        logical_row.append_version(new_version)?;

        self.version_to_row.insert(version_id, row_id);
        self.next_version_id = version_id
            .get()
            .checked_add(1)
            .ok_or(VersionStoreError::VersionIdExhausted)?;

        Ok(version_id)
    }

    /// Close the current version of a logical row.
    ///
    /// The row and all of its historical versions remain in the store.
    /// This represents the storage-layer DELETE operation for this
    /// prototype. It does not physically remove user data from Arrow.
    pub fn delete(
        &mut self,
        row_id: RowId,
        expected_current_version: VersionId,
        deleting_transaction_id: TransactionId,
    ) -> Result<(), VersionStoreError> {
        if deleting_transaction_id == INVALID_TRANSACTION_ID {
            return Err(VersionStoreError::InvalidTransactionId);
        }

        let logical_row = self
            .rows
            .get(&row_id)
            .ok_or(VersionStoreError::RowNotFound(row_id))?;

        let current = logical_row
            .current_version()
            .ok_or(VersionStoreError::NoOpenVersion(row_id))?;

        if current.version_id() != expected_current_version {
            return Err(VersionStoreError::CurrentVersionMismatch {
                row_id,
                expected: expected_current_version,
                actual: current.version_id(),
            });
        }

        let logical_row = self
            .rows
            .get_mut(&row_id)
            .expect("row was validated above");

        logical_row
            .current_version_mut()
            .expect("current version was validated above")
            .close(deleting_transaction_id)?;

        Ok(())
    }

    pub fn get_row(&self, row_id: RowId) -> Option<&LogicalRow> {
        self.rows.get(&row_id)
    }

    pub fn get_version(
        &self,
        version_id: VersionId,
    ) -> Option<&VersionedRow> {
        let row_id = self.version_to_row.get(&version_id)?;
        let row = self.rows.get(row_id)?;

        row.versions()
            .iter()
            .find(|version| version.version_id() == version_id)
    }

    pub fn get_current_version(
        &self,
        row_id: RowId,
    ) -> Option<&VersionedRow> {
        self.rows.get(&row_id)?.current_version()
    }

    pub fn versions_for_row(
        &self,
        row_id: RowId,
    ) -> Option<&[VersionedRow]> {
        Some(self.rows.get(&row_id)?.versions())
    }

    pub fn row_count(&self) -> usize {
        self.rows.len()
    }

    pub fn version_count(&self) -> usize {
        self.version_to_row.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Return all logical row IDs currently in the store.
    ///
    /// HashMap iteration order is unspecified.
    pub fn row_ids(&self) -> Vec<RowId> {
        self.rows.keys().copied().collect()
    }

    /// Validate the internal row/version directory.
    ///
    /// This checks:
    /// - Every VersionId is globally unique.
    /// - Every version belongs to its containing RowId.
    /// - The reverse VersionId lookup is consistent.
    /// - A logical row has no more than one open version.
    pub fn validate(&self) -> Result<(), VersionStoreError> {
        let mut seen_version_ids = HashSet::new();

        for (row_id, logical_row) in &self.rows {
            if logical_row.row_id != *row_id {
                return Err(VersionStoreError::InternalInvariant(
                    "logical row key does not match its RowId",
                ));
            }

            let mut open_versions = 0usize;

            for version in logical_row.versions() {
                if version.row_id() != *row_id {
                    return Err(VersionStoreError::InternalInvariant(
                        "version RowId does not match containing row",
                    ));
                }

                if !seen_version_ids.insert(version.version_id()) {
                    return Err(VersionStoreError::DuplicateVersionId(
                        version.version_id(),
                    ));
                }

                if self.version_to_row.get(&version.version_id())
                    != Some(row_id)
                {
                    return Err(VersionStoreError::InternalInvariant(
                        "version-to-row index is inconsistent",
                    ));
                }

                if version.is_open() {
                    open_versions += 1;
                }
            }

            if open_versions > 1 {
                return Err(VersionStoreError::InternalInvariant(
                    "logical row has multiple open versions",
                ));
            }
        }

        if seen_version_ids.len() != self.version_to_row.len() {
            return Err(VersionStoreError::InternalInvariant(
                "version-to-row index contains an unknown version",
            ));
        }

        Ok(())
    }

    fn allocate_version_id(
        &mut self,
    ) -> Result<VersionId, VersionStoreError> {
        let version_id = self.peek_next_version_id()?;

        self.next_version_id = version_id
            .get()
            .checked_add(1)
            .ok_or(VersionStoreError::VersionIdExhausted)?;

        Ok(version_id)
    }

    fn peek_next_version_id(
        &self,
    ) -> Result<VersionId, VersionStoreError> {
        if self.next_version_id == 0 {
            return Err(VersionStoreError::VersionIdExhausted);
        }

        let candidate = VersionId::new(self.next_version_id);

        if candidate.get().checked_add(1).is_none() {
            return Err(VersionStoreError::VersionIdExhausted);
        }

        if self.version_to_row.contains_key(&candidate) {
            return Err(VersionStoreError::DuplicateVersionId(candidate));
        }

        Ok(candidate)
}
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VersionStoreError {
    RowAlreadyExists(RowId),
    RowNotFound(RowId),
    NoOpenVersion(RowId),
    InvalidInsertXmin,
    InvalidTransactionId,
    NewVersionXminMismatch {
        expected: TransactionId,
        actual: TransactionId,
    },
    CurrentVersionMismatch {
        row_id: RowId,
        expected: VersionId,
        actual: VersionId,
    },
    DuplicateVersionId(VersionId),
    VersionIdExhausted,
    VersionedRow(VersionedRowError),
    InternalInvariant(&'static str),
}

impl From<VersionedRowError> for VersionStoreError {
    fn from(value: VersionedRowError) -> Self {
        Self::VersionedRow(value)
    }
}

impl fmt::Display for VersionStoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RowAlreadyExists(row_id) => {
                write!(f, "row {row_id} already exists")
            }
            Self::RowNotFound(row_id) => {
                write!(f, "row {row_id} was not found")
            }
            Self::NoOpenVersion(row_id) => {
                write!(f, "row {row_id} has no open version")
            }
            Self::InvalidInsertXmin => {
                write!(f, "insert xmin must not be zero")
            }
            Self::InvalidTransactionId => {
                write!(f, "transaction ID must not be zero")
            }
            Self::NewVersionXminMismatch { expected, actual } => {
                write!(
                    f,
                    "new version xmin mismatch: expected {expected}, \
                     got {actual}"
                )
            }
            Self::CurrentVersionMismatch {
                row_id,
                expected,
                actual,
            } => {
                write!(
                    f,
                    "current version mismatch for row {row_id}: \
                     expected {expected}, got {actual}"
                )
            }
            Self::DuplicateVersionId(version_id) => {
                write!(f, "duplicate version ID {version_id}")
            }
            Self::VersionIdExhausted => {
                write!(f, "version ID counter exhausted")
            }
            Self::VersionedRow(error) => {
                write!(f, "versioned row error: {error}")
            }
            Self::InternalInvariant(message) => {
                write!(f, "version store invariant failed: {message}")
            }
        }
    }
}

impl std::error::Error for VersionStoreError {}

#[cfg(test)]
mod tests {
    use super::*;

    fn tuple(xmin: u32, tid_block: u32) -> PgTupleMeta {
        PgTupleMeta::new_insert(xmin, tid_block, 1)
    }

    #[test]
    fn insert_creates_first_version() {
        let mut store = VersionStore::new();

        let row_id = RowId::new(1);

        let version_id = store
            .insert(row_id, 10, 0, tuple(100, 1))
            .unwrap();

        assert_eq!(version_id, VersionId::new(1));
        assert_eq!(store.row_count(), 1);
        assert_eq!(store.version_count(), 1);

        let current = store.get_current_version(row_id).unwrap();

        assert_eq!(current.version_id(), version_id);
        assert_eq!(current.metadata.tuple.xmin, 100);
        assert_eq!(current.metadata.tuple.xmax, 0);

        store.validate().unwrap();
    }

    #[test]
    fn update_preserves_old_version_and_appends_new_version() {
        let mut store = VersionStore::new();

        let row_id = RowId::new(1);

        let first_version = store
            .insert(row_id, 10, 0, tuple(100, 1))
            .unwrap();

        let second_version = store
            .update(
                row_id,
                first_version,
                200,
                11,
                0,
                tuple(200, 2),
            )
            .unwrap();

        assert_eq!(store.version_count(), 2);

        let versions = store.versions_for_row(row_id).unwrap();

        assert_eq!(versions.len(), 2);

        assert_eq!(
            versions[0].version_id(),
            first_version
        );

        assert_eq!(
            versions[0].metadata.tuple.xmin,
            100
        );

        assert_eq!(
            versions[0].metadata.tuple.xmax,
            200
        );

        assert_eq!(
            versions[1].version_id(),
            second_version
        );

        assert_eq!(
            versions[1].metadata.tuple.xmin,
            200
        );

        assert_eq!(
            versions[1].metadata.tuple.xmax,
            0
        );

        assert_eq!(
            store.get_current_version(row_id).unwrap().version_id(),
            second_version
        );

        store.validate().unwrap();
    }

    #[test]
    fn multiple_updates_keep_all_versions() {
        let mut store = VersionStore::new();
        let row_id = RowId::new(5);

        let v1 = store
            .insert(row_id, 1, 0, tuple(100, 1))
            .unwrap();

        let v2 = store
            .update(row_id, v1, 200, 2, 0, tuple(200, 2))
            .unwrap();

        let v3 = store
            .update(row_id, v2, 300, 3, 0, tuple(300, 3))
            .unwrap();

        let versions = store.versions_for_row(row_id).unwrap();

        assert_eq!(versions.len(), 3);
        assert_eq!(versions[0].metadata.tuple.xmax, 200);
        assert_eq!(versions[1].metadata.tuple.xmax, 300);
        assert_eq!(versions[2].metadata.tuple.xmax, 0);

        assert_eq!(
            store.get_current_version(row_id).unwrap().version_id(),
            v3
        );

        store.validate().unwrap();
    }

    #[test]
    fn delete_closes_but_does_not_remove_version() {
        let mut store = VersionStore::new();
        let row_id = RowId::new(9);

        let version_id = store
            .insert(row_id, 1, 0, tuple(100, 1))
            .unwrap();

        store
            .delete(row_id, version_id, 200)
            .unwrap();

        assert_eq!(store.row_count(), 1);
        assert_eq!(store.version_count(), 1);
        assert!(store.get_current_version(row_id).is_none());

        let historical = store.get_version(version_id).unwrap();

        assert_eq!(historical.metadata.tuple.xmax, 200);
        assert_eq!(historical.closed_by, Some(200));

        store.validate().unwrap();
    }

    #[test]
    fn failed_update_does_not_close_old_version() {
        let mut store = VersionStore::new();
        let row_id = RowId::new(10);

        let v1 = store
            .insert(row_id, 1, 0, tuple(100, 1))
            .unwrap();

        let result = store.update(
            row_id,
            v1,
            200,
            2,
            0,
            tuple(201, 2),
        );

        assert!(matches!(
            result,
            Err(VersionStoreError::NewVersionXminMismatch { .. })
        ));

        let current = store.get_current_version(row_id).unwrap();

        assert_eq!(current.version_id(), v1);
        assert_eq!(current.metadata.tuple.xmax, 0);
        assert_eq!(store.version_count(), 1);
    }

    #[test]
    fn update_nonexistent_row_fails() {
        let mut store = VersionStore::new();

        let result = store.update(
            RowId::new(404),
            VersionId::new(1),
            200,
            2,
            0,
            tuple(200, 2),
        );

        assert!(matches!(
            result,
            Err(VersionStoreError::RowNotFound(_))
        ));
    }
}