//! Parquet output: the files a run writes, in memory mode and streaming, and
//! the streaming CLOSURE search that feeds them.

use super::*;
use crate::modality::ShapeClass;
use arrow::array::{
    ArrayRef, BooleanArray, Float64Array, Int32Array, Int32Builder, ListBuilder, StringArray,
    UInt32Array, UInt64Array,
};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use parquet::arrow::ArrowWriter;
use parquet::file::properties::WriterProperties;
use std::collections::HashMap;
use std::fs::File;
use std::sync::mpsc::channel;
use std::sync::{Arc, Mutex};
use std::thread;

/// Configuration for streaming mode
/// Used with `closure_parallel_streaming()` for memory-efficient processing
pub struct StreamingConfig {
    pub file_path: String,
    pub batch_size: usize,
    pub show_progress: bool,
    /// Which sample layout to write. Defaults to the counts layout.
    pub format: OutputFormat,
}

impl StreamingConfig {
    /// Stream the counts layout to `file_path` in batches of `batch_size` rows.
    pub fn new(file_path: impl Into<String>, batch_size: usize, show_progress: bool) -> Self {
        Self {
            file_path: file_path.into(),
            batch_size,
            show_progress,
            format: OutputFormat::default(),
        }
    }
}

/// Result of streaming operation
pub struct StreamingResult {
    pub total_combinations: usize,
    pub file_path: String,
}

/// Create a Parquet writer for the results table with appropriate schema
/// Now stores samples as a list column instead of expanding them
pub(crate) fn create_results_writer(
    file_path: &str,
) -> Result<ArrowWriter<File>, Box<dyn std::error::Error>> {
    // Create schema with id column, samples as list column, plus horns column
    // Note: List items are marked as nullable to match what Arrow's ListBuilder produces
    let fields = vec![
        Field::new("id", DataType::Float64, false),
        Field::new(
            "sample",
            DataType::List(Arc::new(Field::new("item", DataType::Int32, true))),
            false,
        ), // true for nullable items
        Field::new("horns", DataType::Float64, false),
    ];

    let schema = Arc::new(Schema::new(fields));

    let file = File::create(file_path)?;
    let props = WriterProperties::builder().build();
    let writer = ArrowWriter::try_new(file, schema, Some(props))?;

    Ok(writer)
}

/// Create a simple Parquet writer for samples only
/// For streaming: each row is a sample, with positions as columns (pos1, pos2, ..., posN)
/// This allows streaming while maintaining a fixed schema
pub(crate) fn create_samples_writer(
    file_path: &str,
    sample_size: usize,
) -> Result<ArrowWriter<File>, Box<dyn std::error::Error>> {
    // Create schema where each position in the sample is a column
    // Column names will be pos1, pos2, pos3, etc.
    let fields: Vec<Field> = (1..=sample_size)
        .map(|i| Field::new(format!("pos{}", i), DataType::Int32, false))
        .collect();

    let schema = Arc::new(Schema::new(fields));

    let file = File::create(file_path)?;
    let props = WriterProperties::builder().build();
    let writer = ArrowWriter::try_new(file, schema, Some(props))?;

    Ok(writer)
}

/// Create a simple Parquet writer for horns values only
pub(crate) fn create_horns_writer(
    file_path: &str,
) -> Result<ArrowWriter<File>, Box<dyn std::error::Error>> {
    // Schema with just a horns column
    let fields = vec![Field::new("horns", DataType::Float64, false)];

    let schema = Arc::new(Schema::new(fields));

    let file = File::create(file_path)?;
    let props = WriterProperties::builder().build();
    let writer = ArrowWriter::try_new(file, schema, Some(props))?;

    Ok(writer)
}

/// Convert samples to a RecordBatch for the samples-only file
/// Each row is a sample, with positions as columns for R compatibility
pub(crate) fn samples_to_record_batch<U>(
    samples: &[Vec<U>],
) -> Result<RecordBatch, Box<dyn std::error::Error>>
where
    U: Integer + ToPrimitive + Copy,
{
    if samples.is_empty() {
        return Err("No samples to write".into());
    }

    let sample_size = samples[0].len();

    // Create arrays for each position (column)
    let mut arrays: Vec<ArrayRef> = Vec::with_capacity(sample_size);

    // For each position in the samples
    for pos in 0..sample_size {
        // Collect values at this position from all samples
        let values: Vec<i32> = samples
            .iter()
            .map(|sample| U::to_i32(&sample[pos]).unwrap())
            .collect();
        arrays.push(Arc::new(Int32Array::from(values)));
    }

    // Create schema with column names pos1, pos2, pos3, etc.
    let fields: Vec<Field> = (1..=sample_size)
        .map(|i| Field::new(format!("pos{}", i), DataType::Int32, false))
        .collect();
    let schema = Arc::new(Schema::new(fields));

    RecordBatch::try_new(schema, arrays).map_err(|e| e.into())
}

/// Convert horns values to a RecordBatch
pub(crate) fn horns_to_record_batch(
    horns_values: &[f64],
) -> Result<RecordBatch, Box<dyn std::error::Error>> {
    let horns_array = Arc::new(Float64Array::from(horns_values.to_vec()));

    // Create schema
    let fields = vec![Field::new("horns", DataType::Float64, false)];
    let schema = Arc::new(Schema::new(fields));

    RecordBatch::try_new(schema, vec![horns_array]).map_err(|e| e.into())
}

/// A Parquet writer and the schema of the file it writes.
pub(crate) type SchemaWriter = (ArrowWriter<File>, Arc<Schema>);

/// Create writers for statistics tables: `metrics_main`, `metrics_horns` and
/// `frequency`, each with its schema.
pub(crate) fn create_stats_writers(
    base_path: &str,
) -> Result<[SchemaWriter; 3], Box<dyn std::error::Error>> {
    // Metrics main writer
    let metrics_main_schema = Arc::new(Schema::new(vec![
        Field::new("samples_all", DataType::Float64, false),
        Field::new("values_all", DataType::Float64, false),
    ]));
    let metrics_main_file = File::create(format!("{}metrics_main.parquet", base_path))?;
    let metrics_main_writer =
        ArrowWriter::try_new(metrics_main_file, metrics_main_schema.clone(), None)?;

    // Metrics horns writer
    let metrics_horns_schema = Arc::new(Schema::new(vec![
        Field::new("mean", DataType::Float64, false),
        Field::new("uniform", DataType::Float64, false),
        Field::new("sd", DataType::Float64, false),
        Field::new("cv", DataType::Float64, false),
        Field::new("mad", DataType::Float64, false),
        Field::new("min", DataType::Float64, false),
        Field::new("median", DataType::Float64, false),
        Field::new("max", DataType::Float64, false),
        Field::new("range", DataType::Float64, false),
        Field::new("single_peak_ceiling", DataType::Float64, false),
        Field::new("beyond_single_peak", DataType::Boolean, false),
    ]));
    let metrics_horns_file = File::create(format!("{}metrics_horns.parquet", base_path))?;
    let metrics_horns_writer =
        ArrowWriter::try_new(metrics_horns_file, metrics_horns_schema.clone(), None)?;

    // Frequency writer with samples column first
    let frequency_schema = Arc::new(Schema::new(vec![
        Field::new("samples", DataType::Utf8, false),
        Field::new("value", DataType::Float64, false),
        Field::new("f_expected", DataType::Float64, false),
        Field::new("f_representative", DataType::Float64, false),
        Field::new("f_relative", DataType::Float64, false),
    ]));
    let frequency_file = File::create(format!("{}frequency.parquet", base_path))?;
    let frequency_writer = ArrowWriter::try_new(frequency_file, frequency_schema.clone(), None)?;

    Ok([
        (metrics_main_writer, metrics_main_schema),
        (metrics_horns_writer, metrics_horns_schema),
        (frequency_writer, frequency_schema),
    ])
}

/// Convert results table to a RecordBatch for Parquet writing
/// Now properly handles samples as a list column
pub(crate) fn results_to_record_batch<U>(
    results: &ResultsTable<U>,
    start_idx: usize,
    end_idx: usize,
) -> Result<RecordBatch, Box<dyn std::error::Error>>
where
    U: IntegerType,
{
    // Create arrays for each column
    let mut arrays: Vec<ArrayRef> = Vec::new();

    // Add ID column
    let id_data: Vec<f64> = results.id[start_idx..end_idx].to_vec();
    arrays.push(Arc::new(Float64Array::from(id_data)));

    // Add samples column as a list using the standard ListBuilder.
    // Samples are expanded from their counts one at a time, so the legacy
    // layout never needs the whole matrix in memory at once.
    let mut list_builder = ListBuilder::new(Int32Builder::new());

    for i in start_idx..end_idx {
        for &val in &results.sample(i) {
            list_builder.values().append_value(U::to_i32(&val).unwrap());
        }
        // Mark the end of this list
        list_builder.append(true);
    }

    arrays.push(Arc::new(list_builder.finish()));

    // Add horns column
    let horns_data: Vec<f64> = results.horns[start_idx..end_idx].to_vec();
    arrays.push(Arc::new(Float64Array::from(horns_data)));

    // Create schema - matching the schema from create_results_writer
    let fields = vec![
        Field::new("id", DataType::Float64, false),
        Field::new(
            "sample",
            DataType::List(Arc::new(Field::new("item", DataType::Int32, true))),
            false,
        ), // true for nullable items
        Field::new("horns", DataType::Float64, false),
    ];

    let schema = Arc::new(Schema::new(fields));

    RecordBatch::try_new(schema, arrays).map_err(|e| e.into())
}

/// The directory a streaming run writes into, created if missing, with the
/// trailing separator [`normalize_base_path`] adds.
///
/// Streaming used to read a `file_path` that was not an existing directory as
/// a file-name prefix (`out` gave `out_counts.parquet`) where memory mode wrote
/// `out/counts.parquet`. It also never created a missing directory named with
/// a trailing slash, then reported the failed run as zero samples found.
pub(crate) fn prepare_output_dir(file_path: &str) -> Result<String, ParameterError> {
    let base_path = normalize_base_path(file_path);
    std::fs::create_dir_all(&base_path).map_err(|e| {
        ParameterError::Output(format!(
            "could not create output directory '{base_path}': {e}"
        ))
    })?;
    Ok(base_path)
}

/// Append a trailing separator so `{base_path}name.parquet` lands inside the
/// directory the caller named.
/// An empty path means the current directory, not the filesystem root.
pub(crate) fn normalize_base_path(file_path: &str) -> String {
    if file_path.is_empty() {
        "./".to_string()
    } else if file_path.ends_with('/') {
        file_path.to_string()
    } else {
        format!("{}/", file_path)
    }
}

/// Write the four statistics tables that accompany every result set.
///
/// Shared by both techniques and both modes, so a `metrics_horns.parquet` means
/// the same thing wherever it came from.
pub(crate) fn write_statistics_files<U>(
    base_path: &str,
    results: &ResultListFromMeanSdN<U>,
) -> Result<(), Box<dyn std::error::Error>> {
    let [(mut mm_writer, mm_schema), (mut mh_writer, mh_schema), (mut freq_writer, freq_schema)] =
        create_stats_writers(base_path)?;

    // Write metrics_main
    let mm_batch = RecordBatch::try_new(
        mm_schema,
        vec![
            Arc::new(Float64Array::from(vec![results.metrics_main.samples_all])),
            Arc::new(Float64Array::from(vec![results.metrics_main.values_all])),
        ],
    );
    mm_writer.write(&mm_batch?)?;
    mm_writer.close()?;

    // Write metrics_horns
    let mh_batch = RecordBatch::try_new(
        mh_schema,
        vec![
            Arc::new(Float64Array::from(vec![results.metrics_horns.mean])),
            Arc::new(Float64Array::from(vec![results.metrics_horns.uniform])),
            Arc::new(Float64Array::from(vec![results.metrics_horns.sd])),
            Arc::new(Float64Array::from(vec![results.metrics_horns.cv])),
            Arc::new(Float64Array::from(vec![results.metrics_horns.mad])),
            Arc::new(Float64Array::from(vec![results.metrics_horns.min])),
            Arc::new(Float64Array::from(vec![results.metrics_horns.median])),
            Arc::new(Float64Array::from(vec![results.metrics_horns.max])),
            Arc::new(Float64Array::from(vec![results.metrics_horns.range])),
            Arc::new(Float64Array::from(vec![
                results.metrics_horns.single_peak_ceiling,
            ])),
            Arc::new(BooleanArray::from(vec![
                results.metrics_horns.beyond_single_peak,
            ])),
        ],
    );
    mh_writer.write(&mh_batch?)?;
    mh_writer.close()?;

    // Write frequency table
    let freq_batch = RecordBatch::try_new(
        freq_schema,
        vec![
            Arc::new(StringArray::from(
                results.frequency.samples_group().to_vec(),
            )),
            Arc::new(Float64Array::from(results.frequency.value().to_vec())),
            Arc::new(Float64Array::from(results.frequency.f_expected().to_vec())),
            Arc::new(Float64Array::from(
                results.frequency.f_representative().to_vec(),
            )),
            Arc::new(Float64Array::from(results.frequency.f_relative().to_vec())),
        ],
    );
    freq_writer.write(&freq_batch?)?;
    freq_writer.close()?;

    write_frequency_dist_to_parquet(
        &results.frequency_dist,
        &format!("{}frequency_dist.parquet", base_path),
    )?;
    write_modality_to_parquet(base_path, results)
}

/// Running frequency statistics for the streaming paths.
///
/// Everything here is indexed by grid position, so a sample's count vector —
/// the same one being written to disk — is the only per-sample structure a
/// streaming path needs to build.
pub(crate) struct StreamingFrequencyState {
    current_min_horns: f64,
    current_max_horns: f64,
    /// Summed counts per grid position across all samples.
    all_freq: Vec<i64>,
    /// Summed counts per grid position across the minimum-horns samples.
    min_freq: Vec<i64>,
    /// Summed counts per grid position across the maximum-horns samples.
    max_freq: Vec<i64>,
    min_count: usize,
    max_count: usize,
    /// Flat 2D array for frequency_dist: indexed by [v_idx * (n+1) + count]
    freq_dist: Vec<u32>,
    /// Per-sample shape classification. Streaming sees every sample exactly
    /// once, which is all the shape analysis needs, so it reports the same
    /// classes and the same conditional bounds as memory mode.
    shapes: ShapeAccumulator,
    k: usize,
    n: usize,
}

impl StreamingFrequencyState {
    /// Start tracking a run over `k` grid values with samples of size `n`.
    pub(crate) fn new(k: usize, n: usize, thresholds: &ProminenceThresholds) -> Self {
        Self {
            current_min_horns: f64::INFINITY,
            current_max_horns: f64::NEG_INFINITY,
            all_freq: vec![0; k],
            min_freq: vec![0; k],
            max_freq: vec![0; k],
            min_count: 0,
            max_count: 0,
            freq_dist: vec![0u32; k * (n + 1)],
            shapes: ShapeAccumulator::new(k, n, thresholds),
            k,
            n,
        }
    }

    /// Fold another state over the same grid into this one, so branches can
    /// accumulate locally and take the shared lock once.
    pub(crate) fn merge(&mut self, other: Self) {
        debug_assert_eq!((self.k, self.n), (other.k, other.n));
        for (a, b) in self.all_freq.iter_mut().zip(other.all_freq) {
            *a += b;
        }
        for (a, b) in self.freq_dist.iter_mut().zip(other.freq_dist) {
            *a += b;
        }
        self.shapes.merge(other.shapes);

        // The same tie rule as `update`, applied to a whole group at once.
        if other.min_count > 0 {
            if (other.current_min_horns - self.current_min_horns).abs() < 1e-10 {
                for (a, b) in self.min_freq.iter_mut().zip(other.min_freq) {
                    *a += b;
                }
                self.min_count += other.min_count;
            } else if other.current_min_horns < self.current_min_horns {
                self.current_min_horns = other.current_min_horns;
                self.min_freq = other.min_freq;
                self.min_count = other.min_count;
            }
        }
        if other.max_count > 0 {
            if (other.current_max_horns - self.current_max_horns).abs() < 1e-10 {
                for (a, b) in self.max_freq.iter_mut().zip(other.max_freq) {
                    *a += b;
                }
                self.max_count += other.max_count;
            } else if other.current_max_horns > self.current_max_horns {
                self.current_max_horns = other.current_max_horns;
                self.max_freq = other.max_freq;
                self.max_count = other.max_count;
            }
        }
    }

    /// Fold one sample's counts into the running statistics.
    pub(crate) fn update(&mut self, counts: &[u32], horns: f64) {
        self.shapes.update(counts);
        let stride = self.n + 1;
        for (v_idx, &cnt) in counts.iter().enumerate() {
            self.all_freq[v_idx] += cnt as i64;
            self.freq_dist[v_idx * stride + cnt as usize] += 1;
        }

        // Horns extremes. Ties accumulate into the group; a new extreme
        // replaces it.
        if (horns - self.current_min_horns).abs() < 1e-10 {
            for (acc, &cnt) in self.min_freq.iter_mut().zip(counts.iter()) {
                *acc += cnt as i64;
            }
            self.min_count += 1;
        } else if horns < self.current_min_horns {
            self.current_min_horns = horns;
            self.min_freq.clear();
            self.min_freq.extend(counts.iter().map(|&c| c as i64));
            self.min_count = 1;
        }

        if (horns - self.current_max_horns).abs() < 1e-10 {
            for (acc, &cnt) in self.max_freq.iter_mut().zip(counts.iter()) {
                *acc += cnt as i64;
            }
            self.max_count += 1;
        } else if horns > self.current_max_horns {
            self.current_max_horns = horns;
            self.max_freq.clear();
            self.max_freq.extend(counts.iter().map(|&c| c as i64));
            self.max_count = 1;
        }
    }
}

/// Write a FrequencyDist to a flat Parquet file at `path`.
pub(crate) fn write_frequency_dist_to_parquet(
    dist: &FrequencyDist,
    path: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("value", DataType::Float64, false),
        Field::new("count", DataType::Int32, false),
        Field::new("n_samples", DataType::UInt32, false),
    ]));
    let file = File::create(path)?;
    let mut writer = ArrowWriter::try_new(file, schema.clone(), None)?;
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Float64Array::from(dist.value.clone())),
            Arc::new(Int32Array::from(dist.count.clone())),
            Arc::new(UInt32Array::from(dist.n_samples.clone())),
        ],
    )?;
    writer.write(&batch)?;
    writer.close()?;
    Ok(())
}

/// Write one Parquet file from a schema and its columns.
pub(crate) fn write_table(
    path: &str,
    schema: Arc<Schema>,
    columns: Vec<arrow::array::ArrayRef>,
) -> Result<(), Box<dyn std::error::Error>> {
    let file = File::create(path)?;
    let mut writer = ArrowWriter::try_new(file, schema.clone(), None)?;
    writer.write(&RecordBatch::try_new(schema, columns)?)?;
    writer.close()?;
    Ok(())
}

/// Write the four modality tables.
///
/// These used to be computed and then dropped on the floor: no writer existed
/// for them, so the whole shape analysis was reachable only from Rust. The
/// tables are:
///
/// - `modality_counts`: per-value count range across the whole result set.
/// - `modality_pairs`: whether the ordering of each adjacent value pair is the
///   same in every sample.
/// - `modality_shapes`: **per-shape-class** count range — the conditional
///   bounds. One row per (class, value); `n_samples` is constant within a
///   class.
/// - `modality_summary`: one row. How many samples of each class, whether the
///   search was exhaustive, and the unimodality-deficit spread.
///
/// `modality_shapes` is the table that supports a claim of the form "if the
/// data had this shape, then the count of this value was in this range", which
/// is the only shape claim a single atypical sample cannot defeat.
pub(crate) fn write_modality_to_parquet<U>(
    base_path: &str,
    results: &ResultListFromMeanSdN<U>,
) -> Result<(), Box<dyn std::error::Error>> {
    let counts = &results.modality_counts;
    write_table(
        &format!("{}modality_counts.parquet", base_path),
        Arc::new(Schema::new(vec![
            Field::new("value", DataType::Float64, false),
            Field::new("count_lo", DataType::Int32, false),
            Field::new("count_hi", DataType::Int32, false),
        ])),
        vec![
            Arc::new(Float64Array::from(counts.value.clone())),
            Arc::new(Int32Array::from(counts.count_lo.clone())),
            Arc::new(Int32Array::from(counts.count_hi.clone())),
        ],
    )?;

    let pairs = &results.modality_pairs;
    write_table(
        &format!("{}modality_pairs.parquet", base_path),
        Arc::new(Schema::new(vec![
            Field::new("value_a", DataType::Float64, false),
            Field::new("value_b", DataType::Float64, false),
            Field::new("resolved", DataType::Boolean, false),
            Field::new("a_greater", DataType::Boolean, false),
        ])),
        vec![
            Arc::new(Float64Array::from(pairs.value_a.clone())),
            Arc::new(Float64Array::from(pairs.value_b.clone())),
            Arc::new(BooleanArray::from(pairs.resolved.clone())),
            Arc::new(BooleanArray::from(pairs.a_greater.clone())),
        ],
    )?;

    // Long format: one row per (class, value). Classes with no members
    // contribute no rows.
    let shapes = &results.modality_shapes;
    let grid_values = &results.modality_counts.value;
    let mut s_class = Vec::new();
    let mut s_n = Vec::new();
    let mut s_value = Vec::new();
    let mut s_lo = Vec::new();
    let mut s_hi = Vec::new();
    for bounds in &shapes.bounds {
        for (i, &lo) in bounds.count_lo.iter().enumerate() {
            s_class.push(bounds.class.as_str());
            s_n.push(bounds.n_samples);
            s_value.push(grid_values.get(i).copied().unwrap_or(f64::NAN));
            s_lo.push(lo);
            s_hi.push(bounds.count_hi[i]);
        }
    }
    write_table(
        &format!("{}modality_shapes.parquet", base_path),
        Arc::new(Schema::new(vec![
            Field::new("class", DataType::Utf8, false),
            Field::new("n_samples", DataType::UInt64, false),
            Field::new("value", DataType::Float64, false),
            Field::new("count_lo", DataType::Int32, false),
            Field::new("count_hi", DataType::Int32, false),
        ])),
        vec![
            Arc::new(StringArray::from(s_class)),
            Arc::new(UInt64Array::from(s_n)),
            Arc::new(Float64Array::from(s_value)),
            Arc::new(Int32Array::from(s_lo)),
            Arc::new(Int32Array::from(s_hi)),
        ],
    )?;

    // One row: per-class totals plus the scan's own provenance. `exhaustive` is
    // what tells a reader whether a zero count says something about the
    // original data or only that no sample of that shape was seen.
    let mut fields = vec![
        Field::new("exhaustive", DataType::Boolean, false),
        Field::new("n_scanned", DataType::UInt64, false),
        Field::new("min_prominence", DataType::Float64, false),
        Field::new("deficit_min", DataType::UInt32, false),
        Field::new("deficit_mean", DataType::Float64, false),
        Field::new("deficit_max", DataType::UInt32, false),
        Field::new("bar_gap_min", DataType::UInt32, false),
        Field::new("bar_gap_max", DataType::UInt32, false),
        Field::new("bar_gap_min_share", DataType::Float64, false),
        Field::new("bar_gap_max_share", DataType::Float64, false),
        Field::new("second_peak_min", DataType::UInt32, false),
        Field::new("second_peak_max", DataType::UInt32, false),
        Field::new("edge_drop_min", DataType::UInt32, false),
        Field::new("edge_drop_max", DataType::UInt32, false),
    ];
    let mut columns: Vec<arrow::array::ArrayRef> = vec![
        Arc::new(BooleanArray::from(vec![shapes.exhaustive])),
        Arc::new(UInt64Array::from(vec![shapes.n_scanned])),
        Arc::new(Float64Array::from(vec![shapes.min_prominence])),
        Arc::new(UInt32Array::from(vec![shapes.deficit_min])),
        Arc::new(Float64Array::from(vec![shapes.deficit_mean])),
        Arc::new(UInt32Array::from(vec![shapes.deficit_max])),
        Arc::new(UInt32Array::from(vec![shapes.bar_gap_min])),
        Arc::new(UInt32Array::from(vec![shapes.bar_gap_max])),
        Arc::new(Float64Array::from(vec![shapes.bar_gap_min_share])),
        Arc::new(Float64Array::from(vec![shapes.bar_gap_max_share])),
        Arc::new(UInt32Array::from(vec![shapes.second_peak_min])),
        Arc::new(UInt32Array::from(vec![shapes.second_peak_max])),
        Arc::new(UInt32Array::from(vec![shapes.edge_drop_min])),
        Arc::new(UInt32Array::from(vec![shapes.edge_drop_max])),
    ];
    for class in ShapeClass::all() {
        fields.push(Field::new(
            format!("n_{}", class.as_str()),
            DataType::UInt64,
            false,
        ));
        columns.push(Arc::new(UInt64Array::from(vec![shapes.n_of(class)])));
    }
    // Samples taking each class at some threshold in the band. A zero here,
    // with `exhaustive` true and samples found, is what `can_be` reports as
    // `Some(false)`: the original data did not have that shape.
    for class in ShapeClass::all() {
        fields.push(Field::new(
            format!("band_n_{}", class.as_str()),
            DataType::UInt64,
            false,
        ));
        columns.push(Arc::new(UInt64Array::from(vec![
            shapes.band_n_per_class[class as usize],
        ])));
    }
    write_table(
        &format!("{}modality_summary.parquet", base_path),
        Arc::new(Schema::new(fields)),
        columns,
    )?;

    // The prominence envelope: per-class counts at each rung of the band, one
    // row per (threshold, class). A class can appear only between rungs, so
    // whether any sample takes it is `band_n_*` in `modality_summary`, not a
    // zero on every row here.
    let mut p_prom = Vec::new();
    let mut p_counts = Vec::new();
    let mut p_primary = Vec::new();
    let mut p_class = Vec::new();
    let mut p_n = Vec::new();
    for rung in &shapes.ladder {
        for class in ShapeClass::all() {
            p_prom.push(rung.min_prominence);
            p_counts.push(rung.min_prominence_counts);
            p_primary.push(rung.primary);
            p_class.push(class.as_str());
            p_n.push(rung.n_of(class));
        }
    }
    write_table(
        &format!("{}modality_prominence.parquet", base_path),
        Arc::new(Schema::new(vec![
            Field::new("min_prominence", DataType::Float64, false),
            Field::new("min_prominence_counts", DataType::UInt32, false),
            Field::new("primary", DataType::Boolean, false),
            Field::new("class", DataType::Utf8, false),
            Field::new("n_samples", DataType::UInt64, false),
        ])),
        vec![
            Arc::new(Float64Array::from(p_prom)),
            Arc::new(UInt32Array::from(p_counts)),
            Arc::new(BooleanArray::from(p_primary)),
            Arc::new(StringArray::from(p_class)),
            Arc::new(UInt64Array::from(p_n)),
        ],
    )?;

    Ok(())
}

/// Write the statistics files for a streaming run.
///
/// Rebuilds the same tables memory mode produces from the running state, then
/// hands them to the shared writer, so both modes emit identical files.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_streaming_statistics(
    base_path: &str,
    all_horns: &[f64],
    n_usize: usize,
    grid: &ValueGrid,
    final_freq_state: Arc<Mutex<StreamingFrequencyState>>,
    exhaustive: bool,
    thresholds: &ProminenceThresholds,
    beyond_single_peak: bool,
) -> Result<(), ParameterError> {
    let samples_all = all_horns.len();
    if samples_all == 0 {
        // Still create the files so a reader finds a complete, empty result set.
        let results: ResultListFromMeanSdN<i32> =
            empty_result_list(grid.clone(), n_usize, thresholds, exhaustive);
        return write_statistics_files(base_path, &results).map_err(output_error);
    }

    let values_all = samples_all * n_usize;

    // Calculate horns statistics
    let horns_mean = all_horns.iter().sum::<f64>() / samples_all as f64;
    let horns_sd = {
        let variance = all_horns
            .iter()
            .map(|&h| (h - horns_mean).powi(2))
            .sum::<f64>()
            / samples_all as f64;
        variance.sqrt()
    };

    let mut horns_sorted = all_horns.to_vec();
    horns_sorted.par_sort_unstable_by(|a, b| a.partial_cmp(b).unwrap());
    let horns_min = horns_sorted[0];
    let horns_max = horns_sorted[samples_all - 1];
    let horns_median = median(&horns_sorted);
    let horns_mad = mad(all_horns, horns_median);

    let mut state = final_freq_state.lock().unwrap();
    let k = grid.len();

    // One block of frequency rows per sample category. A single pass can build
    // `f_expected` exactly, but picking a medoid needs the whole group at once,
    // so `f_representative` is NaN here. Both columns therefore mean exactly
    // what they mean in memory mode; the one streaming cannot supply is
    // visibly absent rather than quietly redefined.
    let mut value = Vec::with_capacity(k * SampleCategory::COUNT);
    let mut f_expected = Vec::with_capacity(k * SampleCategory::COUNT);
    let mut f_relative = Vec::with_capacity(k * SampleCategory::COUNT);
    let f_representative = vec![f64::NAN; k * SampleCategory::COUNT];

    let groups: [(&[i64], usize); SampleCategory::COUNT] = [
        (&state.all_freq, samples_all),
        (&state.min_freq, state.min_count),
        (&state.max_freq, state.max_count),
    ];

    for (freqs, group_size) in groups {
        let group_samples = group_size as f64;
        let group_values = (group_size * n_usize) as f64;
        for v_idx in 0..k {
            let count = freqs.get(v_idx).copied().unwrap_or(0) as f64;
            value.push(grid.values()[v_idx]);
            f_expected.push(count / group_samples);
            f_relative.push(count / group_values);
        }
    }

    // Build frequency_dist from the flat 2D array
    let mut dist_value = Vec::new();
    let mut dist_count = Vec::new();
    let mut dist_n_samples = Vec::new();
    let stride = state.n + 1;
    for v_idx in 0..state.k {
        for cnt in 0..=state.n {
            let n_samp = state.freq_dist[v_idx * stride + cnt];
            if n_samp > 0 {
                dist_value.push(grid.values()[v_idx]);
                dist_count.push(cnt as i32);
                dist_n_samples.push(n_samp);
            }
        }
    }
    // Take the accumulator out so it can be finished; the state is discarded
    // immediately afterwards.
    let shapes = std::mem::replace(&mut state.shapes, ShapeAccumulator::new(0, 0, thresholds));
    drop(state);
    let modality_shapes = shapes.finish(exhaustive);

    let frequency_dist = FrequencyDist {
        value: dist_value,
        count: dist_count,
        n_samples: dist_n_samples,
    };
    let (modality_counts, modality_pairs) = compute_modality(&frequency_dist, grid);

    let results: ResultListFromMeanSdN<i32> = ResultListFromMeanSdN {
        metrics_main: MetricsMain {
            samples_all: samples_all as f64,
            values_all: values_all as f64,
        },
        metrics_horns: MetricsHorns {
            mean: horns_mean,
            uniform: horns_uniform(k),
            sd: horns_sd,
            cv: horns_sd / horns_mean,
            mad: horns_mad,
            min: horns_min,
            median: horns_median,
            max: horns_max,
            range: horns_max - horns_min,
            single_peak_ceiling: single_peak_ceiling(k),
            beyond_single_peak,
        },
        frequency: FrequencyTable::new(
            FrequencySamplesColumn::new(k),
            value,
            f_expected,
            f_representative,
            f_relative,
        ),
        frequency_dist,
        modality_counts,
        modality_pairs,
        modality_shapes,
        results: ResultsTable::new(
            Vec::new(),
            SampleCounts::new(grid.clone(), n_usize),
            Vec::new(),
        ),
    };

    write_statistics_files(base_path, &results).map_err(output_error)
}

/// A failed write, as the error the public functions return.
pub(crate) fn output_error(e: impl std::fmt::Display) -> ParameterError {
    ParameterError::Output(format!("failed to write results: {e}"))
}

/// Join a streaming writer thread, turning a write failure or a panic into an
/// error. A run whose samples did not all reach disk must not return `Ok`:
/// its count and statistics would describe samples the files do not hold.
pub(crate) fn join_writer(
    handle: thread::JoinHandle<Result<usize, String>>,
) -> Result<usize, ParameterError> {
    match handle.join() {
        Ok(result) => result.map_err(output_error),
        Err(_) => Err(output_error("the writer thread panicked")),
    }
}

/// Generate all valid combinations (streaming mode) with summary statistics
///
/// This function computes all valid combinations and streams them directly to
/// Parquet files without keeping them in memory. Statistics are computed
/// incrementally.
///
/// Use this when:
/// - Result sets are very large (> 1GB)
/// - You only need file output, not in-memory processing
/// - Memory efficiency is critical
///
/// Returns a StreamingResult with the total count and file path.
///
/// # Parameters
/// - `summary`: The reported statistics and scale; see [`Summary`].
/// - `stop_after`: Optional limit on number of samples to find. If None, finds
///   all samples.
/// - `prominence`: Cutoffs for the shape classification, as fractions of `n`.
///   `None` uses the defaults, which are conventions; see
///   [`ProminenceThresholds`].
pub fn closure_parallel_streaming<T, U>(
    summary: Summary<T, U>,
    config: StreamingConfig,
    stop_after: Option<usize>,
    prominence: Option<ProminenceThresholds>,
) -> Result<StreamingResult, ParameterError>
where
    T: FloatType,
    U: IntegerType + 'static,
{
    let thresholds = checked_thresholds(prominence)?;
    let ctx = ClosureSearchContext::new(summary)?;
    let n_usize = ctx.n;

    // Setup channels for streaming results
    let (tx_results, rx_results) = channel::<Vec<(Vec<u32>, f64)>>();
    let (tx_stats, rx_stats) = channel::<(Vec<f64>, HashMap<i32, i64>)>();

    // Add a flag to track writer thread status
    let writer_failed = Arc::new(AtomicUsize::new(0)); // 0 = ok, 1 = failed
    let writer_failed_for_compute = writer_failed.clone();
    let writer_failed_for_thread = writer_failed.clone();

    // Counter for total combinations found
    let total_counter = Arc::new(AtomicUsize::new(0));
    let counter_for_thread = total_counter.clone();

    let seeds = closure_seeds(&ctx);

    // Progress is reported against the exact number of samples, counted up
    // front. Seeds differ wildly in how many samples they hold, so counting
    // seeds raced to ~95% while most of the work was still ahead. The DP
    // counter is cheap next to a full enumeration (about 0.3 s for n = 120,
    // 24 million samples), but not next to a short one: at n = 400 on 1..=7
    // it took 83 s. With `stop_after`, the limit is the total instead, so
    // progress may end below 100% if fewer samples exist.
    let expected_total = match stop_after {
        _ if !config.show_progress => None,
        Some(limit) => Some(limit),
        None => {
            let to_f64 = |x: T| x.to_f64().unwrap_or(f64::NAN);
            let to_i32 = |x: U| x.to_i32().unwrap_or(i32::MAX);
            closure_count(Summary {
                mean: to_f64(summary.mean),
                sd: to_f64(summary.sd),
                n: to_i32(summary.n),
                scale_min: to_i32(summary.scale_min),
                scale_max: to_i32(summary.scale_max),
                rounding_error_mean: to_f64(summary.rounding_error_mean),
                rounding_error_sd: to_f64(summary.rounding_error_sd),
            })
            .ok()
            .map(|c| usize::try_from(c).unwrap_or(usize::MAX))
        }
    };

    // The value grid every result in this run is indexed on.
    let grid = <Closure as SampleFormat<U>>::value_grid(summary.scale_min, summary.scale_max, 1);
    let grid_len = grid.len();

    // Shared state for tracking min/max horns frequencies
    let freq_state = Arc::new(Mutex::new(StreamingFrequencyState::new(
        grid_len,
        n_usize,
        &thresholds,
    )));
    let freq_state_for_thread = freq_state.clone();

    // One directory per run, as in memory mode.
    let base_path = prepare_output_dir(&config.file_path)?;

    // Spawn the shared writer thread. It owns the output format; this path
    // only feeds it (counts, horns) pairs.
    let writer_handle = <Closure as SampleFormat<U>>::spawn_streaming_writer(
        base_path.clone(),
        grid.clone(),
        n_usize,
        config.batch_size,
        config.format,
        config
            .show_progress
            .then_some((100_000, "combinations", expected_total)),
        rx_results,
        writer_failed_for_thread,
    );

    // Spawn statistics collector thread
    let freq_state_for_stats = freq_state.clone();
    let stats_handle = thread::spawn(move || {
        let mut all_horns = Vec::new();

        while let Ok((horns_batch, _)) = rx_stats.recv() {
            all_horns.extend(horns_batch);
        }

        (all_horns, freq_state_for_stats)
    });

    // Fast path for small stop_after limits: use sequential processing
    if let Some(limit) = stop_after {
        if limit <= 100 {
            // Sequential processing for small limits
            let mut freqs: Vec<f64> = Vec::with_capacity(grid_len);
            let mut found_count = 0;

            for seed in &seeds {
                if found_count >= limit {
                    break;
                }

                let branch_results = closure_branch(seed, &ctx, Some(limit - found_count));

                for counts in branch_results.chunks_exact(grid_len) {
                    if found_count >= limit {
                        break;
                    }

                    // The counts vector already is the frequency vector, so
                    // there is nothing to tabulate here.
                    freqs.clear();
                    freqs.extend(counts.iter().map(|&c| c as f64));
                    let horns = horns_from_counts(&freqs);

                    freq_state_for_thread.lock().unwrap().update(counts, horns);

                    // Send to writer and stats
                    if tx_results.send(vec![(counts.to_vec(), horns)]).is_ok() {
                        let _ = tx_stats.send((vec![horns], HashMap::new()));
                    }

                    found_count += 1;
                }
            }

            // Close channels and wait for completion
            drop(tx_results);
            drop(tx_stats);

            let total_written = join_writer(writer_handle)?;
            let (all_horns, final_freq_state) = stats_handle
                .join()
                .map_err(|_| output_error("the statistics thread panicked"))?;

            // Write statistics files
            write_streaming_statistics(
                &base_path,
                &all_horns,
                n_usize,
                &grid,
                final_freq_state,
                // A search that reached its limit may have seen only part of
                // the space.
                found_count < limit,
                &thresholds,
                ctx.beyond_single_peak(),
            )?;

            return Ok(StreamingResult {
                total_combinations: total_written,
                file_path: config.file_path,
            });
        }
    }

    // Process combinations in parallel (original path for unlimited or large limits)
    seeds.par_iter().for_each(|seed| {
        // Check if writer has failed before doing expensive computation
        if writer_failed_for_compute.load(Ordering::Relaxed) == 1 {
            return;
        }

        // Check if we've reached the stop_after limit
        if let Some(limit) = stop_after {
            if counter_for_thread.load(Ordering::Relaxed) >= limit {
                return;
            }
        }

        // Calculate how many more results we need
        let remaining = if let Some(limit) = stop_after {
            let current = counter_for_thread.load(Ordering::Relaxed);
            if current >= limit {
                return; // Already have enough
            }
            Some(limit - current)
        } else {
            None
        };

        let mut branch_results = closure_branch(seed, &ctx, remaining);
        if branch_results.is_empty() || writer_failed_for_compute.load(Ordering::Relaxed) == 1 {
            return;
        }

        // Claim this branch's share of the limit before touching any
        // statistics, so the running statistics only ever see samples
        // that are also written.
        let found = branch_results.len() / grid_len;
        let current_count = counter_for_thread.fetch_add(found, Ordering::Relaxed);
        if let Some(limit) = stop_after {
            if current_count >= limit {
                return;
            }
            branch_results.truncate((limit - current_count).min(found) * grid_len);
        }

        let mut freqs: Vec<f64> = Vec::with_capacity(grid_len);
        let results_with_horns: Vec<(Vec<u32>, f64)> = branch_results
            .chunks_exact(grid_len)
            .map(|counts| {
                // The counts vector already is the frequency vector.
                freqs.clear();
                freqs.extend(counts.iter().map(|&c| c as f64));
                let horns = horns_from_counts(&freqs);
                (counts.to_vec(), horns)
            })
            .collect();
        let horns_batch: Vec<f64> = results_with_horns.iter().map(|(_, h)| *h).collect();

        // Accumulate locally and take the shared lock once per branch; the
        // per-sample shape classification is the expensive part.
        let mut local = StreamingFrequencyState::new(grid_len, n_usize, &thresholds);
        for (counts, horns) in &results_with_horns {
            local.update(counts, *horns);
        }
        freq_state_for_thread.lock().unwrap().merge(local);

        // A closed channel means the writer failed; it has already
        // reported that.
        let _ = tx_results.send(results_with_horns);
        let _ = tx_stats.send((horns_batch, HashMap::new()));
    });

    // Close channels
    drop(tx_results);
    drop(tx_stats);

    // Wait for threads to complete
    let total_written = join_writer(writer_handle)?;

    let (all_horns, final_freq_state) = stats_handle
        .join()
        .map_err(|_| output_error("the statistics thread panicked"))?;

    // Written even when nothing was found, so a reader always finds a
    // complete result set, as the sequential path above already guarantees.
    write_streaming_statistics(
        &base_path,
        &all_horns,
        n_usize,
        &grid,
        final_freq_state,
        // Every branch adds all it found to the counter, so a total below the
        // limit means no branch was skipped or cut short.
        stop_after.is_none_or(|limit| total_counter.load(Ordering::Relaxed) < limit),
        &thresholds,
        ctx.beyond_single_peak(),
    )?;

    Ok(StreamingResult {
        total_combinations: total_written,
        file_path: config.file_path,
    })
}
