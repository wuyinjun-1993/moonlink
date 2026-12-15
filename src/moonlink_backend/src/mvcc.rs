use std::fmt;

/// PostgreSQL transaction ID.
///
/// This is represented as `u32`, matching PostgreSQL's XID representation.
/// XID 0 is treated here as the invalid/unset value for this storage prototype.
pub type TransactionId = u32;

/// Invalid or unset transaction ID.
pub const INVALID_TRANSACTION_ID: TransactionId = 0;

/// Stable logical identity for a row.
///
/// A RowId identifies the logical row across multiple physical versions.
/// It is deliberately separate from PostgreSQL's TID/CTID.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RowId(pub u64);

impl RowId {
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u64 {
        self.0
    }
}

impl fmt::Display for RowId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Unique identity for one physical version of a logical row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct VersionId(pub u64);

impl VersionId {
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u64 {
        self.0
    }
}

impl fmt::Display for VersionId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Logical representation of the PostgreSQL tuple header fields needed
/// by the initial versioned-columnar storage implementation.
///
/// Important:
/// - This is not PostgreSQL's raw HeapTupleHeaderData memory layout.
/// - `xmax` is not necessarily a deletion marker. PostgreSQL also uses it
///   for tuple locking and MultiXact-related state.
/// - `cid_or_xvac` represents the shared command-ID/XVAC field.
/// - `ctid` and `tid` are kept separately because they have different roles.
/// - This structure alone does not determine tuple visibility.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PgTupleMeta {
    pub xmin: TransactionId,
    pub xmax: TransactionId,

    /// The logical value of PostgreSQL's `t_field3` union.
    ///
    /// Depending on tuple flags, this can represent a command ID or an
    /// update transaction ID (XVAC).
    pub cid_or_xvac: u32,

    /// PostgreSQL tuple infomask.
    pub infomask: u16,

    /// PostgreSQL tuple infomask2.
    pub infomask2: u16,

    /// Block number from the tuple's CTID.
    pub ctid_block: u32,

    /// Offset number from the tuple's CTID.
    pub ctid_offset: u16,

    /// Physical tuple block number represented by this version.
    ///
    /// This is an explicit storage field for the version record. It should
    /// not be assumed to be interchangeable with CTID.
    pub tid_block: u32,

    /// Physical tuple offset represented by this version.
    pub tid_offset: u16,
}

impl PgTupleMeta {
    pub const fn new(
        xmin: TransactionId,
        xmax: TransactionId,
        cid_or_xvac: u32,
        infomask: u16,
        infomask2: u16,
        ctid_block: u32,
        ctid_offset: u16,
        tid_block: u32,
        tid_offset: u16,
    ) -> Self {
        Self {
            xmin,
            xmax,
            cid_or_xvac,
            infomask,
            infomask2,
            ctid_block,
            ctid_offset,
            tid_block,
            tid_offset,
        }
    }

    /// Construct metadata for a newly inserted tuple in the simplified
    /// Milestone 2 storage model.
    ///
    /// The caller must supply the actual PostgreSQL tuple flags and TID
    /// information when integrating this with the native TableAM.
    pub const fn new_insert(
        xmin: TransactionId,
        tid_block: u32,
        tid_offset: u16,
    ) -> Self {
        Self {
            xmin,
            xmax: INVALID_TRANSACTION_ID,
            cid_or_xvac: 0,
            infomask: 0,
            infomask2: 0,
            ctid_block: tid_block,
            ctid_offset: tid_offset,
            tid_block,
            tid_offset,
        }
    }

    /// Return a copy with a new xmax value.
    ///
    /// This helper does not decide whether the xmax represents a committed
    /// deletion, an update, a lock, or a MultiXact. That interpretation
    /// requires PostgreSQL tuple flags and transaction-status information.
    pub const fn with_xmax(self, xmax: TransactionId) -> Self {
        Self { xmax, ..self }
    }

    pub const fn with_ctid(
        self,
        ctid_block: u32,
        ctid_offset: u16,
    ) -> Self {
        Self {
            ctid_block,
            ctid_offset,
            ..self
        }
    }

    pub const fn with_tid(
        self,
        tid_block: u32,
        tid_offset: u16,
    ) -> Self {
        Self {
            tid_block,
            tid_offset,
            ..self
        }
    }
}

/// Metadata identifying one physical row version.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VersionMeta {
    pub row_id: RowId,
    pub version_id: VersionId,
    pub tuple: PgTupleMeta,
}

impl VersionMeta {
    pub const fn new(
        row_id: RowId,
        version_id: VersionId,
        tuple: PgTupleMeta,
    ) -> Self {
        Self {
            row_id,
            version_id,
            tuple,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tuple_metadata_can_be_copied_with_new_xmax() {
        let original = PgTupleMeta::new_insert(100, 10, 2);
        let updated = original.with_xmax(200);

        assert_eq!(original.xmax, INVALID_TRANSACTION_ID);
        assert_eq!(updated.xmax, 200);
        assert_eq!(updated.xmin, original.xmin);
        assert_eq!(updated.tid_block, original.tid_block);
        assert_eq!(updated.tid_offset, original.tid_offset);
    }

    #[test]
    fn row_and_version_ids_are_distinct_types() {
        let row_id = RowId::new(7);
        let version_id = VersionId::new(12);

        assert_eq!(row_id.get(), 7);
        assert_eq!(version_id.get(), 12);
    }
}