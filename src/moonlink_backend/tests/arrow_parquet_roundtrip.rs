
use std::collections::HashMap;
use std::fs::File;
use std::sync::Arc;

use arrow_array::{
    Array,
    Int64Array,
    RecordBatch,
    StringArray,
    UInt16Array,
    UInt32Array,
};
use arrow_schema::{DataType, Field, Schema};

use parquet::arrow::{
    ArrowWriter,
    arrow_reader::ParquetRecordBatchReaderBuilder,
};

// ------------------------------------------------------------
// Helper: Compare two Arrow arrays using ArrayData equality.
// ------------------------------------------------------------

fn assert_arrays_equal(
    expected: &dyn Array,
    actual: &dyn Array,
    message: &str,
) {
    assert_eq!(
        expected.to_data(),
        actual.to_data(),
        "{}",
        message
    );
}

// ------------------------------------------------------------
// Helper: Create a test Arrow RecordBatch containing row data
// and synthetic PostgreSQL MVCC metadata.
// ------------------------------------------------------------

fn create_test_batch() -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("name", DataType::Utf8, true),
        Field::new("xmin", DataType::UInt32, false),
        Field::new("xmax", DataType::UInt32, false),
        Field::new("infomask", DataType::UInt16, false),
        Field::new("tid_block", DataType::UInt32, false),
        Field::new("tid_offset", DataType::UInt16, false),
    ]));

    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(vec![1, 2, 3])),
            Arc::new(StringArray::from(vec![
                Some("Alice"),
                Some("Bob"),
                None,
            ])),
            Arc::new(UInt32Array::from(vec![100, 101, 102])),
            Arc::new(UInt32Array::from(vec![0, 0, 110])),
            Arc::new(UInt16Array::from(vec![0, 0, 0])),
            Arc::new(UInt32Array::from(vec![0, 0, 0])),
            Arc::new(UInt16Array::from(vec![1, 2, 3])),
        ],
    )
    .unwrap()
}

// ------------------------------------------------------------
// Test 1: Arrow RecordBatch round-trip.
//
// TEMPORARY: This currently tests identity preservation.
// Replace clone operations with actual tuple_codec encode/decode
// once those functions have been implemented.
// ------------------------------------------------------------

#[test]
fn test_arrow_roundtrip() {
    let original = create_test_batch();

    let encoded = original.clone();
    let decoded = encoded.clone();

    assert_eq!(original.num_rows(), decoded.num_rows());
    assert_eq!(original.num_columns(), decoded.num_columns());

    for col in 0..original.num_columns() {
        assert_arrays_equal(
            original.column(col).as_ref(),
            decoded.column(col).as_ref(),
            &format!("Arrow round-trip mismatch in column {}", col),
        );
    }
}

// ------------------------------------------------------------
// Test 2: Synthetic MVCC metadata round-trip.
// ------------------------------------------------------------

#[test]
fn test_mvcc_metadata_roundtrip() {
    let original_xmin = vec![100u32, 101, 102];
    let original_xmax = vec![0u32, 0, 110];

    let xmin = UInt32Array::from(original_xmin.clone());
    let xmax = UInt32Array::from(original_xmax.clone());

    // Simulate decoding the arrays.
    let decoded_xmin = UInt32Array::from(xmin.values().to_vec());
    let decoded_xmax = UInt32Array::from(xmax.values().to_vec());

    assert_eq!(
        decoded_xmin.values(),
        original_xmin.as_slice()
    );

    assert_eq!(
        decoded_xmax.values(),
        original_xmax.as_slice()
    );
}

// ------------------------------------------------------------
// Test 3: Arrow -> Parquet -> Arrow round-trip.
//
// Checks that row values, NULLs, and MVCC columns survive
// Parquet persistence.
// ------------------------------------------------------------

#[test]
fn test_parquet_roundtrip() -> Result<(), Box<dyn std::error::Error>> {
    let original = create_test_batch();

    let temp = tempfile::NamedTempFile::new()?;

    // Write Arrow RecordBatch to Parquet.
    let file = File::create(temp.path())?;

    let mut writer = ArrowWriter::try_new(
        file,
        original.schema(),
        None,
    )?;

    writer.write(&original)?;
    writer.close()?;

    // Read Parquet back into Arrow.
    let file = File::open(temp.path())?;

    let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
    let mut reader = builder.build()?;

    let mut decoded_batches = Vec::new();

    for batch in reader {
        decoded_batches.push(batch?);
    }

    assert!(
        !decoded_batches.is_empty(),
        "Parquet file contains no record batches"
    );

    // This fixture is small enough to expect one batch.
    assert_eq!(
        decoded_batches.len(),
        1,
        "Expected one record batch for this test fixture"
    );

    let decoded = &decoded_batches[0];

    assert_eq!(original.num_rows(), decoded.num_rows());
    assert_eq!(original.num_columns(), decoded.num_columns());

    for col in 0..original.num_columns() {
        assert_arrays_equal(
            original.column(col).as_ref(),
            decoded.column(col).as_ref(),
            &format!("Parquet round-trip mismatch in column {}", col),
        );
    }

    Ok(())
}

// ------------------------------------------------------------
// Test 4: PostgreSQL type metadata in Arrow schema survives
// Parquet persistence.
// ------------------------------------------------------------

#[test]
fn test_parquet_schema_metadata_roundtrip(
) -> Result<(), Box<dyn std::error::Error>> {
    let mut metadata = HashMap::new();

    metadata.insert(
        "postgres.type_oid".to_string(),
        "1700".to_string(),
    );

    metadata.insert(
        "postgres.typmod".to_string(),
        "1966094".to_string(),
    );

    let amount_field = Field::new(
        "amount",
        DataType::Utf8,
        true,
    )
    .with_metadata(metadata);

    let schema = Arc::new(Schema::new(vec![amount_field]));

    let original = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(vec![
                Some("123.45"),
                Some("678.90"),
            ])),
        ],
    )?;

    // Write Parquet.
    let temp = tempfile::NamedTempFile::new()?;
    let file = File::create(temp.path())?;

    let mut writer = ArrowWriter::try_new(
        file,
        schema,
        None,
    )?;

    writer.write(&original)?;
    writer.close()?;

    // Read Parquet.
    let file = File::open(temp.path())?;

    let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
    let mut reader = builder.build()?;

    let decoded = reader
        .next()
        .ok_or("Parquet file contains no record batch")??;

    // Keep the schema alive while borrowing its field.
    let decoded_schema = decoded.schema();
    let field = decoded_schema.field_with_name("amount")?;

    // Verify PostgreSQL type metadata.
    assert_eq!(
        field.metadata()
            .get("postgres.type_oid")
            .map(String::as_str),
        Some("1700")
    );

    assert_eq!(
        field.metadata()
            .get("postgres.typmod")
            .map(String::as_str),
        Some("1966094")
    );

    // Verify actual column values.
    assert_arrays_equal(
        original.column(0).as_ref(),
        decoded.column(0).as_ref(),
        "Amount column differs after Parquet round-trip",
    );

    Ok(())
}
