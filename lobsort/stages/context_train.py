"""Extracted from spike_sort_v3.ipynb, cell 37."""

required_label_columns = {"sample_index", "manual_label"}
missing_columns = required_label_columns - set(manual_labels_df.columns)
if missing_columns:
    raise KeyError(f"manual_labels_df is missing: {missing_columns}")
label_columns = ["sample_index", "manual_label"]
label_columns += [
    column for column in ("clip_start", "clip_stop") if column in manual_labels_df
]
training_labels_df = manual_labels_df[label_columns].copy()
training_labels_df["sample_index"] = pd.to_numeric(
    training_labels_df["sample_index"], errors="coerce"
)
training_labels_df = training_labels_df.dropna(
    subset=["sample_index", "manual_label"]
).copy()
training_labels_df["sample_index"] = training_labels_df["sample_index"].astype(int)
training_labels_df = training_labels_df.drop_duplicates(
    subset="sample_index", keep="last"
)
labeled_features_df = candidate_features_df.merge(
    training_labels_df, on="sample_index", how="inner"
)
labeled_features_df = labeled_features_df[labeled_features_df["valid_waveform"]].copy()
if len(labeled_features_df) == 0:
    raise ValueError(
        "No manually labeled candidates matched the candidate feature table."
    )
label_counts = labeled_features_df["manual_label"].value_counts()
print("Training examples by class:")
display(label_counts.rename("number_of_examples"))
if len(label_counts) < 2:
    raise ValueError("At least two manual-label classes are required.")
maximum_possible_pcs = min(
    number_of_waveform_pcs,
    len(waveform_feature_columns),
    max(1, len(labeled_features_df) - 1),
)
waveform_pipeline = Pipeline(
    [
        ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
        ("scaler", StandardScaler()),
        (
            "pca",
            PCA(n_components=maximum_possible_pcs, random_state=classifier_random_seed),
        ),
    ]
)
context_pipeline = Pipeline(
    [
        (
            "imputer",
            SimpleImputer(
                strategy="median", add_indicator=True, keep_empty_features=True
            ),
        ),
        ("scaler", StandardScaler()),
    ]
)
feature_preprocessor = ColumnTransformer(
    [
        ("waveform_shape", waveform_pipeline, waveform_feature_columns),
        ("temporal_and_rhythm", context_pipeline, context_feature_columns),
    ]
)
classifier = RandomForestClassifier(
    n_estimators=number_of_trees,
    min_samples_leaf=minimum_samples_per_leaf,
    class_weight="balanced",
    random_state=classifier_random_seed,
    n_jobs=-1,
    max_features="sqrt",
)
context_classifier = Pipeline(
    [("features", feature_preprocessor), ("classifier", classifier)]
)
X_labeled = labeled_features_df[waveform_feature_columns + context_feature_columns]
y_labeled = labeled_features_df["manual_label"].astype(str)
validation_groups = clip_validation_groups(
    labeled_features_df, validation_block_seconds
)
using_clips = validation_groups is not None
if not using_clips:
    number_of_groups = min(number_of_validation_time_blocks, len(labeled_features_df))
    time_group_edges = np.linspace(
        labeled_features_df["time_seconds"].min(),
        labeled_features_df["time_seconds"].max(),
        number_of_groups + 1,
    )
    validation_groups = np.digitize(
        labeled_features_df["time_seconds"], time_group_edges[1:-1]
    )
unique_validation_groups = np.unique(validation_groups)
folds = []
if len(unique_validation_groups) >= 2:
    n_splits = min(len(unique_validation_groups), number_of_validation_time_blocks)
    if n_splits >= 2:
        splitter = GroupKFold(n_splits=n_splits)
        folds = list(splitter.split(X_labeled, y_labeled, validation_groups))
if using_clips and any(
    y_labeled.iloc[train].nunique() < y_labeled.nunique() for train, _ in folds
):
    folds = []
if folds:
    smallest_training_fold = min(len(train) for train, _ in folds)
    context_classifier.set_params(
        features__waveform_shape__pca__n_components=min(
            maximum_possible_pcs, max(1, smallest_training_fold)
        )
    )
    cross_validated_predictions = cross_val_predict(
        context_classifier,
        X_labeled,
        y_labeled,
        cv=folds,
        method="predict",
        n_jobs=1,
    )
    print(
        "\nWhole-clip validation results:\n"
        if using_clips
        else "\nTime-blocked validation results:\n"
    )
    print(
        classification_report(y_labeled, cross_validated_predictions, zero_division=0)
    )
    validation_balanced_accuracy = balanced_accuracy_score(
        y_labeled, cross_validated_predictions
    )
    print("Balanced validation accuracy:", round(validation_balanced_accuracy, 3))
    ConfusionMatrixDisplay.from_predictions(
        y_labeled, cross_validated_predictions, cmap="Blues", xticks_rotation=45
    )
    plt.title("Time-blocked validation confusion matrix")
    plt.tight_layout()
    plt.show()
else:
    print(
        "Whole-clip validation unavailable. Label every class in multiple separated clips."
        if using_clips
        else "Time-blocked validation unavailable. Label examples in more time blocks."
    )
context_classifier.fit(X_labeled, y_labeled)
print(
    f"\nContext-aware classifier fitted using {len(labeled_features_df)} manually labeled examples."
)
