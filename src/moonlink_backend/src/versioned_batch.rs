
use crate::mvcc::{PgTupleMeta, RowId, VersionId, VersionMeta};

use arrow::compute::concat_batches;
use arrow_array::{
    Array, RecordBatch, StringArray, UInt16Array, UInt32Array, UInt64Array,
};
use arrow_schema::{DataType, Field, Schema};

use std::collections::HashSet;
use std::fmt;
use std::sync::Arc;

/// Arrow column names reserved for version metadata.
pub const ROW_ID_COLUMN: &str = "_mc_row_id";
pub const VERSION_ID_COLUMN: &str = "_mc_version_id";
pub const XMIN_COLUMN: &str = "_mc_xmin";
pub const XMAX_COLUMN: &str = "_mc_xmax";
pub const CID_OR_XVAC_COLUMN: &str = "_mc_cid_or_xvac";
pub const INFOMASK_COLUMN: &str = "_mc_infomask";
pub const INFOMASK2_COLUMN: &str = "_mc_infomask2";
pub const CTID_BLOCK_COLUMN: &str = "_mc_ctid_block";
pub const CTID_OFFSET_COLUMN: &str = "_mc_ctid_offset";
pub const TID_BLOCK_COLUMN: &str = "_mc_tid_block";
pub const TID_OFFSET_COLUMN: &str = "_mc_tid_offset";

/// Reserved column containing serialized original user schema metadata.
///
/// The JSON value is repeated for every row so that the metadata survives
/// Arrow-to-Parquet-to-Arrow serialization without relying on Parquet
/// preserving arbitrary Arrow schema-level metadata.
pub const USER_SCHEMA_METADATA_COLUMN: &str =
    "_mc_user_schema_metadata";

/// All reserved metadata column names.
pub const VERSION_METADATA_COLUMNS: [&str; 12] = [
    ROW_ID_COLUMN,
    VERSION_ID_COLUMN,
    XMIN_COLUMN,
    XMAX_COLUMN,
    CID_OR_XVAC_COLUMN,
    INFOMASK_COLUMN,
    INFOMASK2_COLUMN,
    CTID_BLOCK_COLUMN,
    CTID_OFFSET_COLUMN,
    TID_BLOCK_COLUMN,
    TID_OFFSET_COLUMN,
    USER_SCHEMA_METADATA_COLUMN,
];

/// Arrow user data plus row-aligned PostgreSQL version metadata.
///
/// The user-data batch contains only user columns. The metadata vector
/// contains exactly one VersionMeta for every row in the batch.
#[derive(Debug, Clone)]
pub struct VersionedRecordBatch {
    batch: RecordBatch,
    metadata: Vec<VersionMeta>,
}

impl VersionedRecordBatch {
    /// Construct a versioned batch.
    ///
    /// The metadata vector must have exactly one entry per Arrow row.
    /// Version IDs must be unique within this batch.
    pub fn try_new(
        batch: RecordBatch,
        metadata: Vec<VersionMeta>,
    ) -> Result<Self, VersionedBatchError> {
        if batch.num_rows() != metadata.len() {
            return Err(VersionedBatchError::RowCountMismatch {
                arrow_rows: batch.num_rows(),
                metadata_rows: metadata.len(),
            });
        }

        Self::validate_user_schema(&batch)?;

        let mut seen_version_ids = HashSet::with_capacity(metadata.len());

        for item in &metadata {
            if !seen_version_ids.insert(item.version_id) {
                return Err(VersionedBatchError::DuplicateVersionId(
                    item.version_id,
                ));
            }
        }

        Ok(Self { batch, metadata })
    }

    /// Return the user-data Arrow batch.
    pub fn batch(&self) -> &RecordBatch {
        &self.batch
    }

    /// Return the row-aligned version metadata.
    pub fn metadata(&self) -> &[VersionMeta] {
        &self.metadata
    }

    pub fn num_rows(&self) -> usize {
        self.batch.num_rows()
    }

    pub fn num_columns(&self) -> usize {
        self.batch.num_columns()
    }

    pub fn is_empty(&self) -> bool {
        self.batch.num_rows() == 0
    }

    pub fn version_meta_at(&self, row_offset: usize) -> Option<&VersionMeta> {
        self.metadata.get(row_offset)
    }

    pub fn row_metadata(&self, row_offset: usize) -> Option<&VersionMeta> {
        self.metadata.get(row_offset)
    }

    /// Materialize user columns and version metadata as one Arrow batch.
    ///
    /// The resulting batch can be written to Parquet.
    ///
    /// Original user schema metadata is serialized into the reserved
    /// USER_SCHEMA_METADATA_COLUMN.
    ///
    /// An empty batch cannot store nonempty schema metadata in a row-based
    /// column. In that case this method returns an explicit error.
    pub fn to_record_batch(
        &self,
    ) -> Result<RecordBatch, VersionedBatchError> {
        Self::validate_user_schema(&self.batch)?;

        let original_schema = self.batch.schema();
        let original_schema_metadata = original_schema.metadata();

        let user_metadata_json =
            serde_json::to_string(original_schema_metadata)
                .map_err(|error| {
                    VersionedBatchError::SchemaMetadataSerialization(
                        error.to_string(),
                    )
                })?;

        if self.batch.num_rows() == 0
            && !original_schema_metadata.is_empty()
        {
            return Err(
                VersionedBatchError::CannotPersistSchemaMetadataForEmptyBatch,
            );
        }

        let mut fields: Vec<Field> = self
            .batch
            .schema()
            .fields()
            .iter()
            .map(|field| field.as_ref().clone())
            .collect();

        let mut columns: Vec<Arc<dyn Array>> =
            self.batch.columns().to_vec();

        let row_ids: Vec<u64> = self
            .metadata
            .iter()
            .map(|item| item.row_id.get())
            .collect();

        let version_ids: Vec<u64> = self
            .metadata
            .iter()
            .map(|item| item.version_id.get())
            .collect();

        let xmin: Vec<u32> = self
            .metadata
            .iter()
            .map(|item| item.tuple.xmin)
            .collect();

        let xmax: Vec<u32> = self
            .metadata
            .iter()
            .map(|item| item.tuple.xmax)
            .collect();

        let cid_or_xvac: Vec<u32> = self
            .metadata
            .iter()
            .map(|item| item.tuple.cid_or_xvac)
            .collect();

        let infomask: Vec<u16> = self
            .metadata
            .iter()
            .map(|item| item.tuple.infomask)
            .collect();

        let infomask2: Vec<u16> = self
            .metadata
            .iter()
            .map(|item| item.tuple.infomask2)
            .collect();

        let ctid_block: Vec<u32> = self
            .metadata
            .iter()
            .map(|item| item.tuple.ctid_block)
            .collect();

        let ctid_offset: Vec<u16> = self
            .metadata
            .iter()
            .map(|item| item.tuple.ctid_offset)
            .collect();

        let tid_block: Vec<u32> = self
            .metadata
            .iter()
            .map(|item| item.tuple.tid_block)
            .collect();

        let tid_offset: Vec<u16> = self
            .metadata
            .iter()
            .map(|item| item.tuple.tid_offset)
            .collect();

        Self::append_column(
            &mut fields,
            &mut columns,
            ROW_ID_COLUMN,
            DataType::UInt64,
            Arc::new(UInt64Array::from(row_ids)),
        );

        Self::append_column(
            &mut fields,
            &mut columns,
            VERSION_ID_COLUMN,
            DataType::UInt64,
            Arc::new(UInt64Array::from(version_ids)),
        );

        Self::append_column(
            &mut fields,
            &mut columns,
            XMIN_COLUMN,
            DataType::UInt32,
            Arc::new(UInt32Array::from(xmin)),
        );

        Self::append_column(
            &mut fields,
            &mut columns,
            XMAX_COLUMN,
            DataType::UInt32,
            Arc::new(UInt32Array::from(xmax)),
        );

        Self::append_column(
            &mut fields,
            &mut columns,
            CID_OR_XVAC_COLUMN,
            DataType::UInt32,
            Arc::new(UInt32Array::from(cid_or_xvac)),
        );

        Self::append_column(
            &mut fields,
            &mut columns,
            INFOMASK_COLUMN,
            DataType::UInt16,
            Arc::new(UInt16Array::from(infomask)),
        );

        Self::append_column(
            &mut fields,
            &mut columns,
            INFOMASK2_COLUMN,
            DataType::UInt16,
            Arc::new(UInt16Array::from(infomask2)),
        );

        Self::append_column(
            &mut fields,
            &mut columns,
            CTID_BLOCK_COLUMN,
            DataType::UInt32,
            Arc::new(UInt32Array::from(ctid_block)),
        );

        Self::append_column(
            &mut fields,
            &mut columns,
            CTID_OFFSET_COLUMN,
            DataType::UInt16,
            Arc::new(UInt16Array::from(ctid_offset)),
        );

        Self::append_column(
            &mut fields,
            &mut columns,
            TID_BLOCK_COLUMN,
            DataType::UInt32,
            Arc::new(UInt32Array::from(tid_block)),
        );

        Self::append_column(
            &mut fields,
            &mut columns,
            TID_OFFSET_COLUMN,
            DataType::UInt16,
            Arc::new(UInt16Array::from(tid_offset)),
        );

        // Store the original schema metadata in a regular Arrow column.
        // Repeating it per row makes it independent of Parquet schema metadata.
        let metadata_values = vec![
            user_metadata_json;
            self.batch.num_rows()
        ];

        Self::append_column(
            &mut fields,
            &mut columns,
            USER_SCHEMA_METADATA_COLUMN,
            DataType::Utf8,
            Arc::new(StringArray::from(metadata_values)),
        );

        // Do not rely on schema-level metadata for persistence.
        let schema = Arc::new(Schema::new(fields));

        let result = RecordBatch::try_new(schema, columns)?;

        if result.num_rows() != self.batch.num_rows() {
            return Err(VersionedBatchError::InternalInvariant(
                "materialized batch row count changed",
            ));
        }

        Ok(result)
    }

    /// Reconstruct a VersionedRecordBatch from one materialized Arrow batch.
    ///
    /// The input must contain all reserved metadata columns, including
    /// USER_SCHEMA_METADATA_COLUMN.
    pub fn from_record_batch(
        record_batch: RecordBatch,
    ) -> Result<Self, VersionedBatchError> {
        let row_ids =
            Self::read_u64_column(&record_batch, ROW_ID_COLUMN)?;

        let version_ids =
            Self::read_u64_column(&record_batch, VERSION_ID_COLUMN)?;

        let xmin =
            Self::read_u32_column(&record_batch, XMIN_COLUMN)?;

        let xmax =
            Self::read_u32_column(&record_batch, XMAX_COLUMN)?;

        let cid_or_xvac =
            Self::read_u32_column(&record_batch, CID_OR_XVAC_COLUMN)?;

        let infomask =
            Self::read_u16_column(&record_batch, INFOMASK_COLUMN)?;

        let infomask2 =
            Self::read_u16_column(&record_batch, INFOMASK2_COLUMN)?;

        let ctid_block =
            Self::read_u32_column(&record_batch, CTID_BLOCK_COLUMN)?;

        let ctid_offset =
            Self::read_u16_column(&record_batch, CTID_OFFSET_COLUMN)?;

        let tid_block =
            Self::read_u32_column(&record_batch, TID_BLOCK_COLUMN)?;

        let tid_offset =
            Self::read_u16_column(&record_batch, TID_OFFSET_COLUMN)?;

        let original_metadata =
            Self::read_user_schema_metadata(&record_batch)?;

        let row_count = record_batch.num_rows();

        let lengths = [
            row_ids.len(),
            version_ids.len(),
            xmin.len(),
            xmax.len(),
            cid_or_xvac.len(),
            infomask.len(),
            infomask2.len(),
            ctid_block.len(),
            ctid_offset.len(),
            tid_block.len(),
            tid_offset.len(),
        ];

        if lengths.iter().any(|length| *length != row_count) {
            return Err(VersionedBatchError::MetadataLengthMismatch);
        }

        let mut metadata = Vec::with_capacity(row_count);

        for index in 0..row_count {
            let tuple = PgTupleMeta::new(
                xmin[index],
                xmax[index],
                cid_or_xvac[index],
                infomask[index],
                infomask2[index],
                ctid_block[index],
                ctid_offset[index],
                tid_block[index],
                tid_offset[index],
            );

            metadata.push(VersionMeta::new(
                RowId::new(row_ids[index]),
                VersionId::new(version_ids[index]),
                tuple,
            ));
        }

        // Rebuild the user-only schema and column list.
        let schema = record_batch.schema();

        let mut user_fields = Vec::new();
        let mut user_columns: Vec<Arc<dyn Array>> = Vec::new();

        for (field, column) in schema
            .fields()
            .iter()
            .zip(record_batch.columns().iter())
        {
            if VERSION_METADATA_COLUMNS.contains(&field.name().as_str()) {
                continue;
            }

            user_fields.push(field.as_ref().clone());
            user_columns.push(Arc::clone(column));
        }

        let user_schema = Arc::new(Schema::new_with_metadata(
            user_fields,
            original_metadata,
        ));

        let user_batch =
            RecordBatch::try_new(user_schema, user_columns)?;

        Self::try_new(user_batch, metadata)
    }

    /// Reconstruct a versioned batch from all Arrow batches returned by
    /// a Parquet reader.
    ///
    /// Parquet readers may return one or many RecordBatches regardless of
    /// how many batches were originally written. This method combines them
    /// before decoding version metadata.
    pub fn from_record_batches(
        batches: &[RecordBatch],
    ) -> Result<Self, VersionedBatchError> {
        let first = batches
            .first()
            .ok_or(VersionedBatchError::EmptyRecordBatches)?;

        let schema = first.schema();

        let combined = concat_batches(
            &schema,
            batches.iter(),
        )?;

        Self::from_record_batch(combined)
    }

    /// Read and validate the serialized original user schema metadata.
    ///
    /// Every row must contain the same metadata JSON value. An empty batch
    /// has no row from which to recover metadata, so it is treated as having
    /// an empty metadata map.
    fn read_user_schema_metadata(
        batch: &RecordBatch,
    ) -> Result<std::collections::HashMap<String, String>, VersionedBatchError>
    {
        let column = Self::get_column(
            batch,
            USER_SCHEMA_METADATA_COLUMN,
        )?;

        let array = column
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or_else(|| {
                VersionedBatchError::WrongColumnType {
                    column: USER_SCHEMA_METADATA_COLUMN,
                    expected: DataType::Utf8,
                    actual: batch
                        .schema()
                        .field_with_name(USER_SCHEMA_METADATA_COLUMN)
                        .map(|field| field.data_type().clone())
                        .unwrap_or(DataType::Null),
                }
            })?;

        Self::check_no_nulls(
            USER_SCHEMA_METADATA_COLUMN,
            array,
        )?;

        if array.is_empty() {
            return Ok(std::collections::HashMap::new());
        }

        let serialized = array.value(0);

        // All rows must carry exactly the same schema metadata.
        for index in 1..array.len() {
            if array.value(index) != serialized {
                return Err(
                    VersionedBatchError::InconsistentSchemaMetadata,
                );
            }
        }

        serde_json::from_str::<
            std::collections::HashMap<String, String>,
        >(serialized)
        .map_err(|error| {
            VersionedBatchError::SchemaMetadataDeserialization(
                error.to_string(),
            )
        })
    }

    fn append_column(
        fields: &mut Vec<Field>,
        columns: &mut Vec<Arc<dyn Array>>,
        name: &str,
        data_type: DataType,
        array: Arc<dyn Array>,
    ) {
        fields.push(Field::new(name, data_type, false));
        columns.push(array);
    }

    fn validate_user_schema(
        batch: &RecordBatch,
    ) -> Result<(), VersionedBatchError> {
        for field in batch.schema().fields() {
            if VERSION_METADATA_COLUMNS.contains(&field.name().as_str()) {
                return Err(VersionedBatchError::ReservedColumnName(
                    field.name().clone(),
                ));
            }
        }

        Ok(())
    }

    fn read_u64_column(
        batch: &RecordBatch,
        name: &'static str,
    ) -> Result<Vec<u64>, VersionedBatchError> {
        let column = Self::get_column(batch, name)?;

        let array = column
            .as_any()
            .downcast_ref::<UInt64Array>()
            .ok_or_else(|| {
                VersionedBatchError::WrongColumnType {
                    column: name,
                    expected: DataType::UInt64,
                    actual: batch
                        .schema()
                        .field_with_name(name)
                        .map(|field| field.data_type().clone())
                        .unwrap_or(DataType::Null),
                }
            })?;

        Self::check_no_nulls(name, array)?;

        Ok(array.values().to_vec())
    }

    fn read_u32_column(
        batch: &RecordBatch,
        name: &'static str,
    ) -> Result<Vec<u32>, VersionedBatchError> {
        let column = Self::get_column(batch, name)?;

        let array = column
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| {
                VersionedBatchError::WrongColumnType {
                    column: name,
                    expected: DataType::UInt32,
                    actual: batch
                        .schema()
                        .field_with_name(name)
                        .map(|field| field.data_type().clone())
                        .unwrap_or(DataType::Null),
                }
            })?;

        Self::check_no_nulls(name, array)?;

        Ok(array.values().to_vec())
    }

    fn read_u16_column(
        batch: &RecordBatch,
        name: &'static str,
    ) -> Result<Vec<u16>, VersionedBatchError> {
        let column = Self::get_column(batch, name)?;

        let array = column
            .as_any()
            .downcast_ref::<UInt16Array>()
            .ok_or_else(|| {
                VersionedBatchError::WrongColumnType {
                    column: name,
                    expected: DataType::UInt16,
                    actual: batch
                        .schema()
                        .field_with_name(name)
                        .map(|field| field.data_type().clone())
                        .unwrap_or(DataType::Null),
                }
            })?;

        Self::check_no_nulls(name, array)?;

        Ok(array.values().to_vec())
    }

    fn get_column<'a>(
        batch: &'a RecordBatch,
        name: &'static str,
    ) -> Result<&'a Arc<dyn Array>, VersionedBatchError> {
        batch
            .column_by_name(name)
            .ok_or(VersionedBatchError::MissingColumn(name))
    }

    fn check_no_nulls(
        name: &'static str,
        array: &dyn Array,
    ) -> Result<(), VersionedBatchError> {
        if array.null_count() > 0 {
            return Err(VersionedBatchError::NullMetadataValue(name));
        }

        Ok(())
    }
}

#[derive(Debug)]
pub enum VersionedBatchError {
    RowCountMismatch {
        arrow_rows: usize,
        metadata_rows: usize,
    },
    DuplicateVersionId(VersionId),
    ReservedColumnName(String),
    MissingColumn(&'static str),
    NullMetadataValue(&'static str),
    WrongColumnType {
        column: &'static str,
        expected: DataType,
        actual: DataType,
    },
    MetadataLengthMismatch,
    EmptyRecordBatches,
    InconsistentSchemaMetadata,
    CannotPersistSchemaMetadataForEmptyBatch,
    SchemaMetadataSerialization(String),
    SchemaMetadataDeserialization(String),
    InternalInvariant(&'static str),
    Arrow(arrow_schema::ArrowError),
}

impl From<arrow_schema::ArrowError> for VersionedBatchError {
    fn from(value: arrow_schema::ArrowError) -> Self {
        Self::Arrow(value)
    }
}

impl fmt::Display for VersionedBatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RowCountMismatch {
                arrow_rows,
                metadata_rows,
            } => write!(
                f,
                "Arrow row count ({arrow_rows}) does not match metadata row count ({metadata_rows})"
            ),

            Self::DuplicateVersionId(version_id) => {
                write!(f, "duplicate version ID {version_id} in batch")
            }

            Self::ReservedColumnName(name) => {
                write!(
                    f,
                    "user schema contains reserved metadata column {name}"
                )
            }

            Self::MissingColumn(name) => {
                write!(f, "required metadata column {name} is missing")
            }

            Self::NullMetadataValue(name) => {
                write!(f, "metadata column {name} contains null values")
            }

            Self::WrongColumnType {
                column,
                expected,
                actual,
            } => write!(
                f,
                "metadata column {column} has type {actual:?}; expected {expected:?}"
            ),

            Self::MetadataLengthMismatch => {
                write!(f, "metadata columns have inconsistent lengths")
            }

            Self::EmptyRecordBatches => {
                write!(
                    f,
                    "cannot reconstruct a versioned batch from zero Arrow batches"
                )
            }

            Self::InconsistentSchemaMetadata => {
                write!(
                    f,
                    "schema metadata column contains different values across rows"
                )
            }

            Self::CannotPersistSchemaMetadataForEmptyBatch => {
                write!(
                    f,
                    "cannot persist nonempty schema metadata in a zero-row batch"
                )
            }

            Self::SchemaMetadataSerialization(message) => {
                write!(
                    f,
                    "failed to serialize schema metadata: {message}"
                )
            }

            Self::SchemaMetadataDeserialization(message) => {
                write!(
                    f,
                    "failed to deserialize schema metadata: {message}"
                )
            }

            Self::InternalInvariant(message) => {
                write!(f, "versioned batch invariant failed: {message}")
            }

            Self::Arrow(error) => {
                write!(f, "Arrow error: {error}")
            }
        }
    }
}

impl std::error::Error for VersionedBatchError {}
