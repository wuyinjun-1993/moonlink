
use moonlink_backend::mvcc::{
    PgTupleMeta,
    RowId,
    VersionId,
};

use moonlink_backend::version_store::{
    VersionStore,
    VersionStoreError,
};

fn make_tuple(xmin: u32, tid_block: u32) -> PgTupleMeta {
    PgTupleMeta::new_insert(xmin, tid_block, 1)
}

#[test]
fn test_insert_creates_first_version() {
    let mut store = VersionStore::new();

    let row_id = RowId::new(1);

    let version_id = store
        .insert(row_id, 10, 0, make_tuple(100, 1))
        .expect("insert should succeed");

    assert_eq!(version_id, VersionId::new(1));
    assert_eq!(store.row_count(), 1);
    assert_eq!(store.version_count(), 1);

    let current = store
        .get_current_version(row_id)
        .expect("current version should exist");

    assert_eq!(current.row_id(), row_id);
    assert_eq!(current.version_id(), version_id);
    assert_eq!(current.metadata.tuple.xmin, 100);
    assert_eq!(current.metadata.tuple.xmax, 0);
    assert_eq!(current.batch_id, 10);
    assert_eq!(current.row_offset, 0);

    store.validate().expect("store should be valid");
}

#[test]
fn test_update_preserves_old_version() {
    let mut store = VersionStore::new();

    let row_id = RowId::new(1);

    let first_version = store
        .insert(row_id, 10, 0, make_tuple(100, 1))
        .expect("initial insert should succeed");

    let second_version = store
        .update(
            row_id,
            first_version,
            200,
            11,
            0,
            make_tuple(200, 2),
        )
        .expect("update should succeed");

    assert_ne!(first_version, second_version);
    assert_eq!(store.row_count(), 1);
    assert_eq!(store.version_count(), 2);

    let versions = store
        .versions_for_row(row_id)
        .expect("row history should exist");

    assert_eq!(versions.len(), 2);

    // First physical version must remain in history.
    let old_version = &versions[0];

    assert_eq!(old_version.version_id(), first_version);
    assert_eq!(old_version.metadata.tuple.xmin, 100);
    assert_eq!(old_version.metadata.tuple.xmax, 200);
    assert_eq!(old_version.closed_by, Some(200));
    assert!(!old_version.is_open());

    // New physical version must be appended.
    let new_version = &versions[1];

    assert_eq!(new_version.version_id(), second_version);
    assert_eq!(new_version.metadata.tuple.xmin, 200);
    assert_eq!(new_version.metadata.tuple.xmax, 0);
    assert_eq!(new_version.batch_id, 11);
    assert!(new_version.is_open());

    // Both versions represent the same logical row.
    assert_eq!(old_version.row_id(), new_version.row_id());

    let current = store
        .get_current_version(row_id)
        .expect("current version should exist");

    assert_eq!(current.version_id(), second_version);

    store.validate().expect("store should be valid");
}

#[test]
fn test_multiple_updates_preserve_complete_history() {
    let mut store = VersionStore::new();

    let row_id = RowId::new(5);

    let v1 = store
        .insert(row_id, 1, 0, make_tuple(100, 1))
        .unwrap();

    let v2 = store
        .update(
            row_id,
            v1,
            200,
            2,
            0,
            make_tuple(200, 2),
        )
        .unwrap();

    let v3 = store
        .update(
            row_id,
            v2,
            300,
            3,
            0,
            make_tuple(300, 3),
        )
        .unwrap();

    let versions = store
        .versions_for_row(row_id)
        .expect("row history should exist");

    assert_eq!(versions.len(), 3);

    assert_eq!(versions[0].version_id(), v1);
    assert_eq!(versions[0].metadata.tuple.xmin, 100);
    assert_eq!(versions[0].metadata.tuple.xmax, 200);

    assert_eq!(versions[1].version_id(), v2);
    assert_eq!(versions[1].metadata.tuple.xmin, 200);
    assert_eq!(versions[1].metadata.tuple.xmax, 300);

    assert_eq!(versions[2].version_id(), v3);
    assert_eq!(versions[2].metadata.tuple.xmin, 300);
    assert_eq!(versions[2].metadata.tuple.xmax, 0);

    assert_eq!(
        store
            .get_current_version(row_id)
            .unwrap()
            .version_id(),
        v3
    );

    assert_eq!(store.version_count(), 3);

    store.validate().unwrap();
}

#[test]
fn test_delete_closes_version_without_removing_history() {
    let mut store = VersionStore::new();

    let row_id = RowId::new(9);

    let version_id = store
        .insert(row_id, 1, 0, make_tuple(100, 1))
        .unwrap();

    store
        .delete(row_id, version_id, 200)
        .expect("delete should succeed");

    // The logical row remains in the directory.
    assert_eq!(store.row_count(), 1);

    // The physical version remains in history.
    assert_eq!(store.version_count(), 1);

    // There is no longer an open version.
    assert!(store.get_current_version(row_id).is_none());

    // Historical metadata is retained.
    let historical = store
        .get_version(version_id)
        .expect("historical version should still exist");

    assert_eq!(historical.metadata.tuple.xmin, 100);
    assert_eq!(historical.metadata.tuple.xmax, 200);
    assert_eq!(historical.closed_by, Some(200));
    assert!(!historical.is_open());

    store.validate().unwrap();
}

#[test]
fn test_update_nonexistent_row_fails() {
    let mut store = VersionStore::new();

    let result = store.update(
        RowId::new(404),
        VersionId::new(1),
        200,
        2,
        0,
        make_tuple(200, 2),
    );

    assert!(matches!(
        result,
        Err(VersionStoreError::RowNotFound(_))
    ));

    assert_eq!(store.row_count(), 0);
    assert_eq!(store.version_count(), 0);
}

#[test]
fn test_delete_nonexistent_row_fails() {
    let mut store = VersionStore::new();

    let result = store.delete(
        RowId::new(404),
        VersionId::new(1),
        200,
    );

    assert!(matches!(
        result,
        Err(VersionStoreError::RowNotFound(_))
    ));
}

#[test]
fn test_update_with_wrong_current_version_fails() {
    let mut store = VersionStore::new();

    let row_id = RowId::new(1);

    let actual_version = store
        .insert(row_id, 1, 0, make_tuple(100, 1))
        .unwrap();

    let result = store.update(
        row_id,
        VersionId::new(999),
        200,
        2,
        0,
        make_tuple(200, 2),
    );

    assert!(matches!(
        result,
        Err(VersionStoreError::CurrentVersionMismatch { .. })
    ));

    // The failed update must not have modified the old version.
    let current = store.get_current_version(row_id).unwrap();

    assert_eq!(current.version_id(), actual_version);
    assert_eq!(current.metadata.tuple.xmax, 0);
    assert_eq!(store.version_count(), 1);
}

#[test]
fn test_update_with_mismatched_xmin_fails_without_mutation() {
    let mut store = VersionStore::new();

    let row_id = RowId::new(1);

    let first_version = store
        .insert(row_id, 1, 0, make_tuple(100, 1))
        .unwrap();

    let result = store.update(
        row_id,
        first_version,
        200,
        2,
        0,
        make_tuple(201, 2),
    );

    assert!(matches!(
        result,
        Err(VersionStoreError::NewVersionXminMismatch { .. })
    ));

    let current = store.get_current_version(row_id).unwrap();

    assert_eq!(current.version_id(), first_version);
    assert_eq!(current.metadata.tuple.xmax, 0);
    assert_eq!(store.version_count(), 1);
}

#[test]
fn test_duplicate_logical_row_insert_fails() {
    let mut store = VersionStore::new();

    let row_id = RowId::new(1);

    store
        .insert(row_id, 1, 0, make_tuple(100, 1))
        .unwrap();

    let result = store.insert(
        row_id,
        2,
        0,
        make_tuple(200, 2),
    );

    assert!(matches!(
        result,
        Err(VersionStoreError::RowAlreadyExists(_))
    ));

    assert_eq!(store.row_count(), 1);
    assert_eq!(store.version_count(), 1);
}

#[test]
fn test_deleted_row_cannot_be_updated() {
    let mut store = VersionStore::new();

    let row_id = RowId::new(1);

    let version_id = store
        .insert(row_id, 1, 0, make_tuple(100, 1))
        .unwrap();

    store.delete(row_id, version_id, 200).unwrap();

    let result = store.update(
        row_id,
        version_id,
        300,
        2,
        0,
        make_tuple(300, 2),
    );

    assert!(matches!(
        result,
        Err(VersionStoreError::NoOpenVersion(_))
    ));

    assert_eq!(store.version_count(), 1);
    store.validate().unwrap();
}

#[test]
fn test_version_ids_are_unique_across_rows() {
    let mut store = VersionStore::new();

    let first = store
        .insert(
            RowId::new(1),
            1,
            0,
            make_tuple(100, 1),
        )
        .unwrap();

    let second = store
        .insert(
            RowId::new(2),
            1,
            1,
            make_tuple(100, 1),
        )
        .unwrap();

    assert_ne!(first, second);

    assert_eq!(store.version_count(), 2);
    store.validate().unwrap();
}
