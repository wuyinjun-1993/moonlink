
use moonlink_backend::mvcc::{
    PgTupleMeta,
    RowId,
    VersionId,
    VersionMeta,
};

use moonlink_backend::versioned_batch::{
    VersionedBatchError,
    VersionedRecordBatch,
    ROW_ID_COLUMN,
    VERSION_ID_COLUMN,
    XMIN_COLUMN,
    XMAX_COLUMN,
};

use arrow_array::{
    Array,
    Int64Array,
    StringArray,
    UInt64Array,
    UInt32Array,
};

use arrow_schema::{
    DataType,
    Field,
    Schema,
};

use std::sync::Arc;

fn make_user_batch() -> arrow_array::RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("balance", DataType::Int64, false),
        Field::new("name", DataType::Utf8, true),
    ]));

    arrow_array::RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(vec![1, 1, 2])),
            Arc::new(Int64Array::from(vec![100, 200, 500])),
            Arc::new(StringArray::from(vec![
                Some("Alice"),
                Some("Alice"),
                Some("Bob"),
            ])),
        ],
    )
    .unwrap()
}

fn make_metadata() -> Vec<VersionMeta> {
    vec![
        // First physical version of logical row 1.
        VersionMeta::new(
            RowId::new(1),
            VersionId::new(1),
            PgTupleMeta::new_insert(100, 10, 1)
                .with_xmax(200),
        ),

        // Second physical version of logical row 1.
        VersionMeta::new(
            RowId::new(1),
            VersionId::new(2),
            PgTupleMeta::new_insert(200, 11, 1),
        ),

        // First physical version of logical row 2.
        VersionMeta::new(
            RowId::new(2),
            VersionId::new(3),
            PgTupleMeta::new_insert(100, 12, 1),
        ),
    ]
}

fn make_versioned_batch() -> VersionedRecordBatch {
    VersionedRecordBatch::try_new(
        make_user_batch(),
        make_metadata(),
    )
    .expect("versioned batch creation should succeed")
}

#[test]
fn test_create_versioned_batch() {
    let versioned = make_versioned_batch();

    assert_eq!(versioned.num_rows(), 3);
    assert_eq!(versioned.num_columns(), 3);
    assert_eq!(versioned.metadata().len(), 3);

    assert_eq!(
        versioned.metadata()[0].row_id,
        RowId::new(1)
    );

    assert_eq!(
        versioned.metadata()[1].version_id,
        VersionId::new(2)
    );

    assert_eq!(
        versioned.metadata()[2].row_id,
        RowId::new(2)
    );
}

#[test]
fn test_metadata_is_aligned_with_arrow_rows() {
    let versioned = make_versioned_batch();

    let user_batch = versioned.batch();

    let ids = user_batch
        .column_by_name("id")
        .unwrap()
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();

    let balances = user_batch
        .column_by_name("balance")
        .unwrap()
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();

    // Row 0: logical row 1, old value.
    assert_eq!(ids.value(0), 1);
    assert_eq!(balances.value(0), 100);
    assert_eq!(
        versioned.metadata()[0].row_id,
        RowId::new(1)
    );
    assert_eq!(
        versioned.metadata()[0].version_id,
        VersionId::new(1)
    );

    // Row 1: logical row 1, new value.
    assert_eq!(ids.value(1), 1);
    assert_eq!(balances.value(1), 200);
    assert_eq!(
        versioned.metadata()[1].row_id,
        RowId::new(1)
    );
    assert_eq!(
        versioned.metadata()[1].version_id,
        VersionId::new(2)
    );

    // Row 2: logical row 2.
    assert_eq!(ids.value(2), 2);
    assert_eq!(balances.value(2), 500);
    assert_eq!(
        versioned.metadata()[2].row_id,
        RowId::new(2)
    );
}

#[test]
fn test_materialize_metadata_as_arrow_columns() {
    let versioned = make_versioned_batch();

    let materialized = versioned
        .to_record_batch()
        .expect("metadata materialization should succeed");

    assert_eq!(materialized.num_rows(), 3);
    assert_eq!(materialized.num_columns(), 14);

    let row_ids = materialized
        .column_by_name(ROW_ID_COLUMN)
        .unwrap()
        .as_any()
        .downcast_ref::<UInt64Array>()
        .unwrap();

    assert_eq!(row_ids.values().as_ref(), &[1, 1, 2]);

    let version_ids = materialized
        .column_by_name(VERSION_ID_COLUMN)
        .unwrap()
        .as_any()
        .downcast_ref::<UInt64Array>()
        .unwrap();

    assert_eq!(version_ids.values().as_ref(), &[1, 2, 3]);

    let xmin = materialized
        .column_by_name(XMIN_COLUMN)
        .unwrap()
        .as_any()
        .downcast_ref::<UInt32Array>()
        .unwrap();

    assert_eq!(xmin.values().as_ref(), &[100, 200, 100]);

    let xmax = materialized
        .column_by_name(XMAX_COLUMN)
        .unwrap()
        .as_any()
        .downcast_ref::<UInt32Array>()
        .unwrap();

    assert_eq!(xmax.values().as_ref(), &[200, 0, 0]);
}

#[test]
fn test_decode_materialized_batch() {
    let original = make_versioned_batch();

    let materialized = original
        .to_record_batch()
        .expect("materialization should succeed");

    let decoded = VersionedRecordBatch::from_record_batch(
        materialized,
    )
    .expect("decoding should succeed");

    assert_eq!(decoded.num_rows(), original.num_rows());
    assert_eq!(decoded.num_columns(), original.num_columns());

    assert_eq!(
        decoded.metadata(),
        original.metadata()
    );

    let original_ids = original
        .batch()
        .column_by_name("id")
        .unwrap()
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();

    let decoded_ids = decoded
        .batch()
        .column_by_name("id")
        .unwrap()
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();

    assert_eq!(
        original_ids.values().as_ref(),
        decoded_ids.values().as_ref()
    );

    let original_balances = original
        .batch()
        .column_by_name("balance")
        .unwrap()
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();

    let decoded_balances = decoded
        .batch()
        .column_by_name("balance")
        .unwrap()
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();

    assert_eq!(
        original_balances.values().as_ref(),
        decoded_balances.values().as_ref()
    );

    let original_names = original
        .batch()
        .column_by_name("name")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();

    let decoded_names = decoded
        .batch()
        .column_by_name("name")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();

    assert_eq!(
        original_names.to_data(),
        decoded_names.to_data()
    );
}

#[test]
fn test_reject_metadata_row_count_mismatch() {
    let result = VersionedRecordBatch::try_new(
        make_user_batch(),
        Vec::new(),
    );

    assert!(matches!(
        result,
        Err(VersionedBatchError::RowCountMismatch {
            arrow_rows: 3,
            metadata_rows: 0,
        })
    ));
}

#[test]
fn test_reject_duplicate_version_ids() {
    let metadata = vec![
        VersionMeta::new(
            RowId::new(1),
            VersionId::new(1),
            PgTupleMeta::new_insert(100, 1, 1),
        ),
        VersionMeta::new(
            RowId::new(1),
            VersionId::new(1),
            PgTupleMeta::new_insert(200, 2, 1),
        ),
        VersionMeta::new(
            RowId::new(2),
            VersionId::new(3),
            PgTupleMeta::new_insert(100, 3, 1),
        ),
    ];

    let result = VersionedRecordBatch::try_new(
        make_user_batch(),
        metadata,
    );

    assert!(matches!(
        result,
        Err(VersionedBatchError::DuplicateVersionId(
            VersionId(1)
        ))
    ));
}

#[test]
fn test_reject_reserved_user_column_name() {
    let schema = Arc::new(Schema::new(vec![
        Field::new(ROW_ID_COLUMN, DataType::UInt64, false),
    ]));

    let batch = arrow_array::RecordBatch::try_new(
        schema,
        vec![
            Arc::new(UInt64Array::from(vec![1, 2, 3])),
        ],
    )
    .unwrap();

    let metadata = vec![
        VersionMeta::new(
            RowId::new(1),
            VersionId::new(1),
            PgTupleMeta::new_insert(100, 1, 1),
        ),
        VersionMeta::new(
            RowId::new(2),
            VersionId::new(2),
            PgTupleMeta::new_insert(100, 2, 1),
        ),
        VersionMeta::new(
            RowId::new(3),
            VersionId::new(3),
            PgTupleMeta::new_insert(100, 3, 1),
        ),
    ];

    let result = VersionedRecordBatch::try_new(
        batch,
        metadata,
    );

    assert!(matches!(
        result,
        Err(VersionedBatchError::ReservedColumnName(_))
    ));
}
