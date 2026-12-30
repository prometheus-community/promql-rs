//! Shared fold and copied label-value regressions. End-to-end lifecycle,
//! reservation, projection, and bounded-emission tests live in `exec::tests`.
use super::*;
use crate::buffer::Kernel;
use crate::error::EngineError;
use crate::params::{Params, Reach};
use crate::range::{Func, RangeOp};
use datafusion::arrow::array::{Array, AsArray, StringViewArray, StringViewBuilder};
use datafusion::arrow::buffer::Buffer;
use datafusion::arrow::datatypes::{DataType, Field};

fn grid() -> Params {
    Params {
        start_ms: 0,
        end_ms: 200,
        step_ms: 50,
        window_ms: 100,
        offset_ms: 0,
        at_ms: None,
        reach: Reach::NONE,
    }
}

fn export(owner: &Arc<Vec<u8>>, extent: usize) -> StructArray {
    let pointer = std::ptr::NonNull::new(owner.as_ptr() as *mut u8).unwrap();
    // A tiny visible value must not keep this opaque source owner alive.
    let buffer = unsafe { Buffer::from_custom_allocation(pointer, extent, owner.clone()) };
    let mut builder = StringViewBuilder::new();
    let block = builder.append_block(buffer);
    builder.try_append_view(block, 0, 32).unwrap();
    StructArray::new(
        vec![Field::new("pod", DataType::Utf8View, false)].into(),
        vec![Arc::new(builder.finish())],
        None,
    )
}

#[test]
fn copied_values_release_source_children_and_opaque_payload_while_values_live() {
    let owner = Arc::new(vec![b'x'; 1 << 20]);
    let payload = Arc::downgrade(&owner);
    let labels = export(&owner, 1 << 20);
    let child = Arc::downgrade(labels.column(0));
    let first = copy_label_values(&labels, 0);
    let second = copy_label_values(&labels, 0);
    assert_eq!(first, second);
    assert_ne!(first[0].as_ptr(), second[0].as_ptr());
    let expected = first.capacity() * std::mem::size_of::<String>()
        + first.iter().map(String::capacity).sum::<usize>();
    assert_eq!(label_values_heap_size(&first).unwrap(), expected);
    assert!(expected < 1024);
    drop(labels);
    drop(owner);
    assert!(child.upgrade().is_none());
    assert!(payload.upgrade().is_none());
    assert_eq!(first, vec!["x".repeat(32)]);
    assert_eq!(second, first);
}

#[test]
fn owned_value_charge_uses_actual_vector_and_string_capacity() {
    let mut values = Vec::with_capacity(17);
    for value in ["", "non-ASCII-東京", "repeated-long-label-value"] {
        let mut owned = String::with_capacity(value.len() + 100);
        owned.push_str(value);
        values.push(owned);
    }
    let expected = values.capacity() * std::mem::size_of::<String>()
        + values.iter().map(String::capacity).sum::<usize>();
    assert_eq!(label_values_heap_size(&values).unwrap(), expected);
    assert!(expected > values.iter().map(String::len).sum::<usize>());
    assert_eq!(label_values_heap_size(&Vec::new()).unwrap(), 0);
}

#[test]
fn label_capacity_overflow_is_a_resource_error() {
    assert_eq!(checked_label_capacity(0, []).unwrap(), 0);
    assert_eq!(checked_label_capacity(0, [usize::MAX]).unwrap(), usize::MAX);
    for (vector_capacity, string_capacities) in [
        (usize::MAX / std::mem::size_of::<String>() + 1, [0, 0]),
        (1, [usize::MAX, 0]),
        (0, [usize::MAX, 1]),
    ] {
        let error = checked_label_capacity(vector_capacity, string_capacities).unwrap_err();
        assert!(
            matches!(&error, DataFusionError::ResourcesExhausted(m) if m.contains("label charge overflow")),
            "{error:?}"
        );
        let error = EngineError::from(error);
        assert!(!error.is_user_error());
        assert!(
            matches!(
                error,
                EngineError::DataFusion(DataFusionError::ResourcesExhausted(_))
            ),
            "{error:?}"
        );
    }
}

#[test]
fn aliased_source_children_become_independent_owned_values_without_interning() {
    let child = Arc::new(StringViewArray::from_iter_values([
        "long-source-label-value",
    ]));
    let labels = StructArray::new(
        vec![
            Field::new("first", DataType::Utf8View, false),
            Field::new("second", DataType::Utf8View, false),
        ]
        .into(),
        vec![child.clone(), child.clone()],
        None,
    );
    let values = copy_label_values(&labels, 0);
    assert_eq!(
        values,
        vec!["long-source-label-value", "long-source-label-value"]
    );
    assert_ne!(values[0].as_ptr(), values[1].as_ptr());
    let expected = values.capacity() * std::mem::size_of::<String>()
        + values[0].capacity()
        + values[1].capacity();
    assert_eq!(label_values_heap_size(&values).unwrap(), expected);
}

#[test]
fn finalization_retains_window_and_sweep_capacity_until_release_checkpoint() {
    let context = EvalContext::new(
        Kernel::Range(RangeOp::Func(Func::Rate)),
        Params {
            start_ms: 3000,
            end_ms: 6000,
            step_ms: 3000,
            window_ms: 6000,
            ..grid()
        },
    );
    let mut fold = SeriesFold::new(&context);
    let ts: Vec<_> = (0..=3000).collect();
    let vs: Vec<_> = ts
        .iter()
        .map(|t| if t % 2 == 0 { 4. } else { 1. })
        .collect();
    fold.push(&context, &ts, &vs);
    let numeric =
        fold.iterator.as_ref().unwrap().size() - std::mem::size_of::<BufferedSeriesIterator>();
    assert!(numeric >= 1000 * std::mem::size_of::<usize>());
    fold.finish_output(&context);
    assert!(fold.iterator.is_some());
    assert_eq!(fold.out.len(), 2);
    let finalized = fold.heap_size();
    assert_eq!(finalized, numeric + fold.out.heap_size());
    fold.finish_output(&context);
    assert_eq!(fold.heap_size(), finalized);
    fold.release_input();
    assert!(fold.iterator.is_none());
    assert_eq!(finalized - fold.heap_size(), numeric);
    fold.finish_output(&context);
    assert_eq!(fold.out.len(), 2);
}

#[test]
fn empty_chunks_keep_the_block_grid_and_batch_owner_emits_one_empty_row() {
    for kernel in [
        Kernel::Selector(crate::selector::Pick::Value),
        Kernel::Selector(crate::selector::Pick::Timestamp),
        Kernel::Range(RangeOp::Func(Func::Rate)),
    ] {
        let context = EvalContext::new(kernel, grid());
        let mut fold = SeriesFold::new(&context);
        let initial = fold.heap_size();
        fold.push(&context, &[], &[]);
        assert_eq!(fold.heap_size(), initial);
        assert_eq!(context.params(), grid());
        fold.finish_output(&context);
        assert_eq!(fold.out.len(), 0);
        fold.finish_output(&context);
        fold.release_input();
        fold.finish_output(&context);
        assert_eq!(fold.heap_size(), 0);
        let mut output = SamplesBuilder::default();
        fold.out.append_to(&mut output);
        output.finish_row();
        let array = output.take_all();
        assert_eq!(array.len(), 1);
        assert_eq!(array.value_length(0), 0);
        assert!(!array.is_null(0));
    }
}

#[test]
fn singleton_finish_is_idempotent_before_and_after_input_release() {
    for value in [
        -0.0,
        f64::from_bits(0x7ff8_0000_0000_0017),
        f64::from_bits(crate::selector::STALE_NAN_BITS),
    ] {
        let context = EvalContext::new(
            Kernel::Selector(crate::selector::Pick::Value),
            Params {
                start_ms: 50,
                end_ms: 50,
                ..grid()
            },
        );
        let mut fold = SeriesFold::new(&context);
        fold.push(&context, &[49], &[value]);
        fold.finish_output(&context);
        let expected = usize::from(value.to_bits() != crate::selector::STALE_NAN_BITS);
        assert_eq!(fold.out.len(), expected);
        assert_eq!(fold.out.heap_size(), 0);
        fold.finish_output(&context);
        assert_eq!(fold.out.len(), expected);
        fold.release_input();
        fold.finish_output(&context);
        assert_eq!(fold.out.len(), expected);
        if let SingleSeriesSamples::Inline(Some((timestamp, output))) = fold.out {
            assert_eq!(timestamp, 50);
            assert_eq!(output.to_bits(), value.to_bits());
        }
    }
}

#[test]
fn compact_single_series_storage_preserves_bits_and_appends_to_an_open_row() {
    let points = [
        (1, -0.0),
        (2, f64::from_bits(0x7ff8_0000_0000_0017)),
        (3, f64::from_bits(crate::selector::STALE_NAN_BITS)),
        (4, f64::INFINITY),
        (5, f64::NEG_INFINITY),
    ];
    let mut samples = SingleSeriesSamples::Inline(None);
    assert_eq!(samples.len(), 0);
    assert_eq!(samples.heap_size(), 0);
    let mut output = SamplesBuilder::default();
    output.push(0, 9.);
    samples.append_to(&mut output);
    samples.push(points[0].0, points[0].1);
    assert_eq!(samples.heap_size(), 0);
    samples.append_to(&mut output);
    output.finish_row();
    for &(t, v) in &points[1..] {
        samples.push(t, v);
    }
    assert!(matches!(samples, SingleSeriesSamples::Heap { .. }));
    assert_eq!(samples.len(), points.len());
    assert!(samples.heap_size() >= points.len() * 16);
    output.push(-1, 0.);
    samples.append_to(&mut output);
    output.finish_row();
    let array = output.take_all();
    assert_eq!(array.value_offsets(), &[0, 2, 8]);
    let (ts, vs) = crate::series::sample_slices(array.values().as_struct());
    assert_eq!(ts, &[0, 1, -1, 1, 2, 3, 4, 5]);
    assert_eq!(
        vs.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        [
            9.,
            points[0].1,
            0.,
            points[0].1,
            points[1].1,
            points[2].1,
            points[3].1,
            points[4].1
        ]
        .map(f64::to_bits)
    );
}

#[test]
fn copied_output_owns_strings_and_empty_schema_has_real_rows() {
    let long = "long-label-payload".repeat(1000);
    let fields: Fields = vec![Field::new("pod", DataType::Utf8View, false)].into();
    let labels = StructArray::new(
        fields.clone(),
        vec![Arc::new(StringViewArray::from_iter_values([long.as_str()]))],
        None,
    );
    let payload = labels.column(0).as_string_view().data_buffers()[0].data_ptr();
    let values = copy_label_values(&labels, 0);
    let output = emit_label_rows(fields, std::iter::once(&values)).unwrap();
    let output_labels = output.as_struct().column(0).as_string_view();
    assert_ne!(output_labels.data_buffers()[0].data_ptr(), payload);
    assert_ne!(output_labels.value(0).as_ptr(), values[0].as_ptr());
    drop(labels);
    drop(values);
    assert_eq!(output_labels.value(0), long);
    let empty = StructArray::new_empty_fields(3, None);
    let rows = [copy_label_values(&empty, 2), copy_label_values(&empty, 0)];
    assert_eq!(
        emit_label_rows(Fields::empty(), rows.iter()).unwrap().len(),
        2
    );
}

#[test]
fn copied_labels_keep_sliced_rows_field_order_empty_values_and_nested_metadata() {
    let metadata = std::collections::HashMap::from([("label".into(), "preserved".into())]);
    let fields: Fields = vec![
        Field::new("z", DataType::Utf8View, false).with_metadata(metadata.clone()),
        Field::new("a", DataType::Utf8View, false),
    ]
    .into();
    let labels = StructArray::new(
        fields.clone(),
        vec![
            Arc::new(StringViewArray::from_iter_values(["discard", "", "東京"])),
            Arc::new(StringViewArray::from_iter_values([
                "discard",
                "first-long-label-value",
                "",
            ])),
        ],
        None,
    )
    .slice(1, 2);
    let rows = [copy_label_values(&labels, 1), copy_label_values(&labels, 0)];
    drop(labels);
    let output = emit_label_rows(fields.clone(), rows.iter()).unwrap();
    let labels = output.as_struct();
    assert_eq!(labels.fields(), &fields);
    assert_eq!(labels.fields()[0].metadata(), &metadata);
    assert_eq!(labels.column(0).as_string_view().value(0), "東京");
    assert_eq!(labels.column(1).as_string_view().value(0), "");
    assert_eq!(labels.column(0).as_string_view().value(1), "");
    assert_eq!(
        labels.column(1).as_string_view().value(1),
        "first-long-label-value"
    );
}

#[test]
fn output_sample_count_rejects_list_offset_overflow_before_copying() {
    let max = i32::MAX as usize;
    assert_eq!(checked_sample_count([]).unwrap(), 0);
    assert_eq!(checked_sample_count([max - 1, 1, 0]).unwrap(), max);
    assert_eq!(checked_sample_count([max / 2, max / 2, 1]).unwrap(), max);
    for counts in [
        [max, 1],
        [0, max + 1],
        [max / 2 + 1, max / 2 + 1],
        [1, usize::MAX],
    ] {
        let error = checked_sample_count(counts).unwrap_err();
        assert!(
            matches!(&error, DataFusionError::Execution(m) if m.contains("i32::MAX")),
            "{error:?}"
        );
        let error = EngineError::from(error);
        assert!(!error.is_user_error());
        assert!(
            matches!(
                error,
                EngineError::DataFusion(DataFusionError::Execution(_))
            ),
            "{error:?}"
        );
    }
}

type Heap = (*const i64, usize, *const f64, usize);

fn heap(fold: &SeriesFold) -> Option<Heap> {
    match &fold.out {
        SingleSeriesSamples::Heap { timestamps, values } => Some(whole(timestamps, values)),
        SingleSeriesSamples::Inline(_) => None,
    }
}

fn whole(timestamps: &Vec<i64>, values: &Vec<f64>) -> Heap {
    (
        timestamps.as_ptr(),
        timestamps.capacity(),
        values.as_ptr(),
        values.capacity(),
    )
}

fn output(fold: &SeriesFold) -> (Vec<i64>, Vec<f64>) {
    let mut output = SamplesBuilder::default();
    fold.out.append_to(&mut output);
    output.finish_row();
    let array = output.take_all();
    let (ts, vs) = crate::series::sample_slices(array.values().as_struct());
    (ts.to_vec(), vs.to_vec())
}

/// A fold fills the vectors the series before it left, where they are, and
/// leaves them emptied for the next. Only the longest series so far grows
/// them, and a series with one sample or none hands them on as it got them.
#[test]
fn a_fold_fills_the_sample_vectors_the_last_series_left() {
    const STEPS: i64 = 100;
    let context = EvalContext::new(
        Kernel::Selector(crate::selector::Pick::Value),
        Params {
            start_ms: 0,
            end_ms: 50 * (STEPS - 1),
            ..grid()
        },
    );
    let ts: Vec<_> = (0..STEPS).map(|step| 50 * step).collect();
    let vs: Vec<_> = (0..STEPS).map(|step| step as f64).collect();

    // A stream's first series has nothing to fill and grows its own.
    let mut first = SeriesFold::new(&context);
    let empty = first.heap_size();
    first.push(&context, &ts, &vs);
    first.finish_output(&context);
    assert_eq!(output(&first), (ts.clone(), vs.clone()));
    let grown = heap(&first).expect("a second sample");
    assert!(grown.1 >= STEPS as usize && grown.3 >= STEPS as usize);
    let charged = (grown.1 + grown.3) * 8;
    let spare = first.into_spare();
    assert!(spare.timestamps.is_empty() && spare.values.is_empty());
    assert_eq!(whole(&spare.timestamps, &spare.values), grown);

    // One as long starts in them, charges them before it has a sample,
    // fills them without moving them, and holds none of the first one's
    // samples.
    let mut second = SeriesFold::with_spare(&context, spare);
    assert_eq!(heap(&second), Some(grown));
    assert_eq!(second.out.len(), 0);
    assert_eq!(second.heap_size(), empty + charged);
    for step in 0..STEPS {
        second.push(&context, &[50 * step], &[(STEPS + step) as f64]);
        assert_eq!(heap(&second), Some(grown), "moved at step {step}");
    }
    second.finish_output(&context);
    assert_eq!(heap(&second), Some(grown));
    let later: Vec<_> = (0..STEPS).map(|step| (STEPS + step) as f64).collect();
    assert_eq!(output(&second), (ts.clone(), later));

    // One sample goes into them too, and they pass on as they were.
    let mut single = SeriesFold::with_spare(&context, second.into_spare());
    single.push(&context, &[50 * (STEPS - 1)], &[7.]);
    single.finish_output(&context);
    assert_eq!(output(&single), (vec![50 * (STEPS - 1)], vec![7.]));
    assert_eq!(heap(&single), Some(grown));
    single.release_input();
    assert_eq!(single.heap_size(), charged);

    // So does a series with no sample at all.
    let mut none = SeriesFold::with_spare(&context, single.into_spare());
    none.finish_output(&context);
    assert_eq!(output(&none), (vec![], vec![]));
    assert_eq!(heap(&none), Some(grown));

    // A short series after a long one allocates nothing and shrinks nothing.
    let mut short = SeriesFold::with_spare(&context, none.into_spare());
    short.push(&context, &[0, 50], &[1., 2.]);
    short.finish_output(&context);
    assert_eq!(output(&short), (vec![0, 50, 100], vec![1., 2., 2.]));
    assert_eq!(heap(&short), Some(grown));
    assert_eq!(short.out.heap_size(), charged);
}

/// A series left no vectors starts inline and takes two slots at its second
/// sample, as it did before any were left, so a stream's first series is
/// charged what it was. An inline series has none to leave either.
#[test]
fn a_series_left_no_vectors_takes_two_slots_at_its_second_sample() {
    let mut samples = SingleSeriesSamples::with_spare(SpareSamples::default());
    assert!(matches!(samples, SingleSeriesSamples::Inline(None)));
    samples.push(0, 1.);
    assert_eq!(samples.heap_size(), 0);
    let spare = samples.into_spare();
    assert_eq!(spare.timestamps.capacity() + spare.values.capacity(), 0);

    let mut samples = SingleSeriesSamples::with_spare(spare);
    samples.push(0, 1.);
    samples.push(50, 2.);
    assert_eq!(samples.heap_size(), 2 * 16);
}

fn handed(capacity: usize, filled: usize) -> SingleSeriesSamples {
    let mut samples = SingleSeriesSamples::with_spare(SpareSamples {
        timestamps: Vec::with_capacity(capacity),
        values: Vec::with_capacity(capacity),
    });
    for step in 0..filled {
        samples.push(50 * step as i64, step as f64);
    }
    samples
}

fn vectors(samples: &SingleSeriesSamples) -> Option<Heap> {
    match samples {
        SingleSeriesSamples::Heap { timestamps, values } => Some(whole(timestamps, values)),
        SingleSeriesSamples::Inline(_) => None,
    }
}

/// What a series gives back ahead of a batch's charge, sealed or still
/// being filled: whatever it was handed and would not hold had it grown its
/// own vectors. None or one sample goes back inline, more keep the next
/// power of two, and a series that grew alone is left where it is.
#[test]
fn a_series_gives_back_the_vectors_it_would_not_have_grown() {
    let mut untouched = handed(100, 0);
    assert_eq!(untouched.heap_size(), 100 * 16);
    untouched.trim();
    assert!(matches!(untouched, SingleSeriesSamples::Inline(None)));
    assert_eq!(untouched.heap_size(), 0);

    let mut single = handed(100, 1);
    assert_eq!(single.heap_size(), 100 * 16);
    single.trim();
    assert!(matches!(single, SingleSeriesSamples::Inline(Some((0, v))) if v == 0.));

    // An inline series holds nothing to give back.
    let mut inline = handed(0, 1);
    inline.trim();
    assert!(matches!(inline, SingleSeriesSamples::Inline(Some((0, v))) if v == 0.));

    // Ten samples of its own would sit in sixteen slots, and it goes on
    // from those.
    let mut far = handed(100, 10);
    assert_eq!(far.capacity(), 100);
    far.trim();
    assert_eq!(far.len(), 10);
    assert_eq!(far.capacity(), 16);
    assert_eq!(far.heap_size(), 16 * 16);
    far.push(500, 10.);
    let mut output = SamplesBuilder::default();
    far.append_to(&mut output);
    output.finish_row();
    let array = output.take_all();
    let (ts, vs) = crate::series::sample_slices(array.values().as_struct());
    assert_eq!(ts, (0..11).map(|step| 50 * step).collect::<Vec<_>>());
    assert_eq!(vs, (0..11).map(f64::from).collect::<Vec<_>>());

    // What it gives back is everything past that, however little.
    for (capacity, filled, kept) in [(20, 10, 16), (17, 16, 16), (9, 8, 8), (3, 2, 2)] {
        let mut near = handed(capacity, filled);
        near.trim();
        assert_eq!((near.len(), near.capacity()), (filled, kept));
    }

    // Vectors of that size stay where they are, handed or grown, so a
    // second trim moves nothing either.
    for mut kept in [handed(16, 10), handed(0, 10), handed(0, 2), far] {
        let before = vectors(&kept);
        assert!(before.is_some());
        kept.trim();
        assert_eq!(vectors(&kept), before);
    }

    // The capacity a series holds is its own doubling from two.
    for filled in 2..=70 {
        let grown = handed(0, filled);
        assert_eq!(grown.capacity(), filled.next_power_of_two());
    }
}

fn label_rows(columns: &[(&str, &[&str])]) -> StructArray {
    StructArray::new(
        columns
            .iter()
            .map(|(name, _)| Field::new(*name, DataType::Utf8View, false))
            .collect::<Vec<_>>()
            .into(),
        columns
            .iter()
            .map(|(_, values)| {
                Arc::new(StringViewArray::from_iter_values(values.iter())) as Arc<dyn Array>
            })
            .collect(),
        None,
    )
}

/// A series whose label values are as long as those of the one before it
/// calls no allocator for them: the strings are written over, not taken
/// anew. A value one byte longer grows its string, once, and leaves the
/// other alone.
#[test]
fn label_values_as_long_as_the_last_are_written_over_without_an_allocator_call() {
    let labels = label_rows(&[
        ("pod", &["web-1", "web-2", "web-3", "web-10"]),
        ("job", &["api", "api", "db1", "db1"]),
    ]);
    let mut values = Vec::new();
    copy_label_values_into(&labels, 0, &mut values);
    let calls = |row: usize, values: &mut Vec<String>| {
        let before = crate::TEST_ALLOC.snapshot();
        copy_label_values_into(&labels, row, values);
        before.delta_to(crate::TEST_ALLOC.snapshot()).allocs
    };
    assert_eq!(calls(1, &mut values), 0);
    assert_eq!(calls(2, &mut values), 0);
    assert_eq!(values, ["web-3", "db1"]);
    assert_eq!(calls(3, &mut values), 1);
    assert_eq!(values, ["web-10", "db1"]);
}

/// What the next series does with a finished one's label strings: it
/// resizes each to exactly its value's bytes and writes the value over it,
/// so the strings always hold what an owned copy would.
#[test]
fn a_label_string_is_resized_to_exactly_the_value_written_over_it() {
    let long = "a-job-name-longer-than-the-first";
    let labels = label_rows(&[
        (
            "pod",
            &["first-long-label-value", "other-long-label-value", "b", ""],
        ),
        ("job", &["api", long, "x", "y"]),
    ]);
    let owned = |values: &Vec<String>| {
        assert!(values.iter().all(|value| value.capacity() == value.len()));
        label_values_heap_size(values).unwrap()
    };
    // Left nothing, the first series holds what an owned copy would.
    let mut values = Vec::new();
    copy_label_values_into(&labels, 0, &mut values);
    assert_eq!(values, ["first-long-label-value", "api"]);
    assert_eq!(
        owned(&values),
        2 * std::mem::size_of::<String>() + "first-long-label-value".len() + "api".len()
    );
    let (vector, pod) = (values.as_ptr(), values[0].as_ptr());

    // A value as long as the one before it goes into that string as it is.
    // The string of a longer one grows to exactly its length.
    copy_label_values_into(&labels, 1, &mut values);
    assert_eq!(values, ["other-long-label-value", long]);
    assert_eq!((values.as_ptr(), values[0].as_ptr()), (vector, pod));
    assert_eq!(
        owned(&values),
        2 * std::mem::size_of::<String>() + "other-long-label-value".len() + long.len()
    );

    // That of a shorter one shrinks to it: nothing of either long value
    // stays with the series.
    copy_label_values_into(&labels, 2, &mut values);
    assert_eq!(values, ["b", "x"]);
    assert_eq!(values.as_ptr(), vector);
    assert_eq!(owned(&values), 2 * std::mem::size_of::<String>() + 2);
    let job = values[1].as_ptr();

    // An empty value holds nothing, and one byte goes over one byte.
    copy_label_values_into(&labels, 3, &mut values);
    assert_eq!(values, ["", "y"]);
    assert_eq!((values[0].capacity(), values[1].as_ptr()), (0, job));
    assert_eq!(owned(&values), 2 * std::mem::size_of::<String>() + 1);

    for row in 0..labels.len() {
        copy_label_values_into(&labels, row, &mut values);
        let copy = copy_label_values(&labels, row);
        assert_eq!(values, copy);
        assert_eq!(owned(&values), label_values_heap_size(&copy).unwrap());
    }

    // Values a byte or two longer or shorter than the one before them, as
    // the names of neighbouring series are, each leave exactly their bytes.
    let neighbours = label_rows(&[
        ("pod", &["web-9", "web-10", "web-100", "web-8"]),
        ("job", &["api", "api", "api", "api"]),
    ]);
    for row in 0..neighbours.len() {
        copy_label_values_into(&neighbours, row, &mut values);
        assert_eq!(values, copy_label_values(&neighbours, row));
        assert_eq!(
            owned(&values),
            label_values_heap_size(&copy_label_values(&neighbours, row)).unwrap()
        );
    }

    // The vector follows the schema it is given.
    copy_label_values_into(&label_rows(&[("pod", &["only"])]), 0, &mut values);
    assert_eq!(values, ["only"]);
    assert_eq!(
        owned(&values),
        values.capacity() * std::mem::size_of::<String>() + 4
    );
}
