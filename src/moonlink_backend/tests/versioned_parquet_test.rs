
use std::fs::File;
use std::sync::Arc;

use arrow::array::{Int32Array, StringArray};
use arrow::compute::concat_batches;
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;

use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;

use moonlink_backend::mvcc::{PgTupleMeta, RowId, VersionId, VersionMeta};

use moonlink_backend::versioned_batch::{
    VersionedRecordBatch,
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
};

fn make_user_batch(
    ids: Vec<i32>,
    names: Vec<&str>,
) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("name", DataType::Utf8, false),
    ]));

    let id_array = Arc::new(Int32Array::from(ids));
    let name_array = Arc::new(StringArray::from(names));

    RecordBatch::try_new(
        schema,
        vec![id_array, name_array],
    )
    .unwrap()
}

fn make_metadata(
    row_id: u64,
    version_id: u64,
    xmin: u32,
    xmax: u32,
) -> VersionMeta {
    let tuple = PgTupleMeta::new(
        xmin,
        xmax,
        0,  // cid_or_xvac
        0,  // infomask
        0,  // infomask2
        0,  // ctid_block
        1,  // ctid_offset
        0,  // tid_block
        1,  // tid_offset
    );

    VersionMeta::new(
        RowId::new(row_id),
        VersionId::new(version_id),
        tuple,
    )
}

fn read_parquet(path: &std::path::Path) -> Vec<RecordBatch> {
    let file = File::open(path).unwrap();

    let builder =
        ParquetRecordBatchReaderBuilder::try_new(file).unwrap();

    let reader = builder.build().unwrap();

    reader
        .map(|batch| batch.unwrap())
        .collect()
}

fn combine_batches(batches: &[RecordBatch]) -> RecordBatch {
    assert!(
        !batches.is_empty(),
        "Parquet reader returned no record batches"
    );

    concat_batches(
        &batches[0].schema(),
        batches.iter(),
    )
    .unwrap()
}

fn assert_metadata(
    actual: &[VersionMeta],
    expected: &[(u64, u64, u32, u32)],
) {
    assert_eq!(actual.len(), expected.len());

    for (index, (row_id, version_id, xmin, xmax)) in
        expected.iter().enumerate()
    {
        let item = &actual[index];

        assert_eq!(item.row_id, RowId::new(*row_id));
        assert_eq!(item.version_id, VersionId::new(*version_id));
        assert_eq!(item.tuple.xmin, *xmin);
        assert_eq!(item.tuple.xmax, *xmax);
    }
}

#[test]
fn test_versioned_batch_parquet_roundtrip() {
    let temp_dir = tempfile::tempdir().unwrap();
    let path = temp_dir.path().join("versioned_roundtrip.parquet");

    let user_batch = make_user_batch(
        vec![1, 2, 3],
        vec!["alice", "bob", "carol"],
    );

    let metadata = vec![
        make_metadata(1, 1, 10, 0),
        make_metadata(2, 2, 11, 0),
        make_metadata(3, 3, 12, 0),
    ];

    let versioned =
        VersionedRecordBatch::try_new(user_batch, metadata).unwrap();

    let encoded = versioned.to_record_batch().unwrap();

    {
        let file = File::create(&path).unwrap();

        let mut writer = ArrowWriter::try_new(
            file,
            encoded.schema(),
            None,
        )
        .unwrap();

        writer.write(&encoded).unwrap();
        writer.close().unwrap();
    }

    let decoded_batches = read_parquet(&path);

    assert!(
        !decoded_batches.is_empty(),
        "expected at least one batch from Parquet reader"
    );

    let decoded =
        VersionedRecordBatch::from_record_batches(&decoded_batches)
            .unwrap();

    assert_eq!(decoded.num_rows(), 3);
    assert_eq!(decoded.num_columns(), 2);

    assert_metadata(
        decoded.metadata(),
        &[
            (1, 1, 10, 0),
            (2, 2, 11, 0),
            (3, 3, 12, 0),
        ],
    );

    let ids = decoded
        .batch()
        .column(0)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();

    assert_eq!(ids.values(), &[1, 2, 3]);

    let names = decoded
        .batch()
        .column(1)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();

    assert_eq!(
        names.iter().collect::<Vec<_>>(),
        vec![Some("alice"), Some("bob"), Some("carol")]
    );
}

#[test]
fn test_multiple_parquet_batches_preserve_versions() {
    let temp_dir = tempfile::tempdir().unwrap();
    let path = temp_dir.path().join("multiple_versions.parquet");

    // First Arrow batch:
    //
    // Row 1: alice, version 1, later superseded by version 3.
    // Row 2: bob, version 2, still current.
    let first_user_batch = make_user_batch(
        vec![1, 2],
        vec!["alice", "bob"],
    );

    let first_metadata = vec![
        make_metadata(1, 1, 10, 20),
        make_metadata(2, 2, 11, 0),
    ];

    let first_versioned =
        VersionedRecordBatch::try_new(
            first_user_batch,
            first_metadata,
        )
        .unwrap();

    let first_encoded =
        first_versioned.to_record_batch().unwrap();

    // Second Arrow batch:
    //
    // Row 1: alice-v2, version 3, the new version of logical row 1.
    // Row 3: carol, version 4.
    let second_user_batch = make_user_batch(
        vec![1, 3],
        vec!["alice-v2", "carol"],
    );

    let second_metadata = vec![
        make_metadata(1, 3, 20, 0),
        make_metadata(3, 4, 21, 0),
    ];

    let second_versioned =
        VersionedRecordBatch::try_new(
            second_user_batch,
            second_metadata,
        )
        .unwrap();

    let second_encoded =
        second_versioned.to_record_batch().unwrap();

    // Write both Arrow batches into the same Parquet file.
    {
        let file = File::create(&path).unwrap();

        let mut writer = ArrowWriter::try_new(
            file,
            first_encoded.schema(),
            None,
        )
        .unwrap();

        writer.write(&first_encoded).unwrap();
        writer.write(&second_encoded).unwrap();

        writer.close().unwrap();
    }

    // The Parquet reader may return one or more RecordBatches.
    // Its batch boundaries are not guaranteed to match the two writes.
    let decoded_batches = read_parquet(&path);

    assert!(
        !decoded_batches.is_empty(),
        "expected Parquet reader to return at least one batch"
    );

    // Validate the actual number of records, not the reader batch count.
    let total_rows: usize = decoded_batches
        .iter()
        .map(|batch| batch.num_rows())
        .sum();

    assert_eq!(total_rows, 4);

    let decoded =
        VersionedRecordBatch::from_record_batches(&decoded_batches)
            .unwrap();

    assert_eq!(decoded.num_rows(), 4);
    assert_eq!(decoded.num_columns(), 2);

    // Verify all row-version metadata survived in write order.
    assert_metadata(
        decoded.metadata(),
        &[
            (1, 1, 10, 20),
            (2, 2, 11, 0),
            (1, 3, 20, 0),
            (3, 4, 21, 0),
        ],
    );

    // Verify user data and row ordering.
    let ids = decoded
        .batch()
        .column(0)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();

    assert_eq!(ids.values(), &[1, 2, 1, 3]);

    let names = decoded
        .batch()
        .column(1)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();

    assert_eq!(
        names.iter().collect::<Vec<_>>(),
        vec![
            Some("alice"),
            Some("bob"),
            Some("alice-v2"),
            Some("carol"),
        ]
    );
}

#[test]
fn test_parquet_preserves_user_columns_and_metadata() {
    let temp_dir = tempfile::tempdir().unwrap();
    let path = temp_dir.path().join("user_columns.parquet");

    let mut schema_metadata = std::collections::HashMap::new();
    schema_metadata.insert(
        "source".to_string(),
        "versioned_parquet_test".to_string(),
    );
    schema_metadata.insert(
        "schema_version".to_string(),
        "1".to_string(),
    );

    let schema = Arc::new(Schema::new_with_metadata(
        vec![
            Field::new("id", DataType::Int32, false),
            Field::new("name", DataType::Utf8, false),
        ],
        schema_metadata.clone(),
    ));

    let user_batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(vec![10, 20])),
            Arc::new(StringArray::from(vec!["alice", "bob"])),
        ],
    )
    .unwrap();

    let metadata = vec![
        make_metadata(10, 100, 50, 0),
        make_metadata(20, 200, 51, 0),
    ];

    let versioned =
        VersionedRecordBatch::try_new(user_batch, metadata).unwrap();

    let encoded = versioned.to_record_batch().unwrap();

    {
        let file = File::create(&path).unwrap();

        let mut writer = ArrowWriter::try_new(
            file,
            encoded.schema(),
            None,
        )
        .unwrap();

        writer.write(&encoded).unwrap();
        writer.close().unwrap();
    }

    let decoded_batches = read_parquet(&path);
    let combined = combine_batches(&decoded_batches);

    let decoded =
        VersionedRecordBatch::from_record_batch(combined).unwrap();

    assert_eq!(decoded.num_rows(), 2);
    assert_eq!(decoded.num_columns(), 2);

    // Verify the user schema metadata survived.
    let decoded_schema = decoded.batch().schema();

    assert_eq!(
        decoded_schema.metadata().get("source"),
        Some(&"versioned_parquet_test".to_string())
    );

    assert_eq!(
        decoded_schema.metadata().get("schema_version"),
        Some(&"1".to_string())
    );

    let ids = decoded
        .batch()
        .column(0)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();

    assert_eq!(ids.values(), &[10, 20]);

    let names = decoded
        .batch()
        .column(1)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();

    assert_eq!(
        names.iter().collect::<Vec<_>>(),
        vec![Some("alice"), Some("bob")]
    );

    assert_metadata(
        decoded.metadata(),
        &[
            (10, 100, 50, 0),
            (20, 200, 51, 0),
        ],
    );
}

#[test]
fn test_version_metadata_columns_are_present_in_parquet() {
    let temp_dir = tempfile::tempdir().unwrap();
    let path = temp_dir.path().join("metadata_columns.parquet");

    let user_batch = make_user_batch(
        vec![1],
        vec!["alice"],
    );

    let metadata = vec![
        make_metadata(1, 100, 10, 0),
    ];

    let versioned =
        VersionedRecordBatch::try_new(user_batch, metadata).unwrap();

    let encoded = versioned.to_record_batch().unwrap();

    // Verify all reserved metadata columns are materialized.
    for name in [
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
    ] {
        assert!(
            encoded.schema().field_with_name(name).is_ok(),
            "missing metadata field: {name}"
        );
    }

    {
        let file = File::create(&path).unwrap();

        let mut writer = ArrowWriter::try_new(
            file,
            encoded.schema(),
            None,
        )
        .unwrap();

        writer.write(&encoded).unwrap();
        writer.close().unwrap();
    }

    let decoded_batches = read_parquet(&path);
    let combined = combine_batches(&decoded_batches);

    assert_eq!(combined.num_rows(), 1);

    for name in [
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
    ] {
        assert!(
            combined.schema().field_with_name(name).is_ok(),
            "Parquet output lost metadata field: {name}"
        );
    }

    let decoded =
        VersionedRecordBatch::from_record_batch(combined).unwrap();

    assert_eq!(decoded.num_rows(), 1);

    assert_metadata(
        decoded.metadata(),
        &[(1, 100, 10, 0)],
    );
}
