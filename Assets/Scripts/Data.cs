using System;
using System.Collections;
using System.Collections.Generic;
using Microsoft.ML.Data;
using Newtonsoft.Json;
using UnityEngine;

public class LabelConfig
{
    [JsonProperty("label_encoder_classes")]
    public string[] LabelEncoderClasses { get; set; } = Array.Empty<string>();

    [JsonProperty("model_type")]
    public string? model_type { get; set; }

    [JsonProperty("feature_count")]
    public int FeatureCount { get; set; }

    [JsonProperty("target_joints")]
    public string[] TargetJoints { get; set; } = Array.Empty<string>();

    [JsonProperty("description")]
    public string Description { get; set; } = "";

    [JsonProperty("scaler_mean")]
    public double[] ScalerMean { get; set; } = Array.Empty<double>();

    [JsonProperty("scaler_scale")]
    public double[] ScalerScale { get; set; } = Array.Empty<double>();
}

// 测试数据类
public class LandmarkPoint
{
    public double x { get; set; }
    public double y { get; set; }
    public double z { get; set; }
    public double visibility { get; set; }
}

public class Landmarks
{
    public LandmarkPoint nose { get; set; } = new LandmarkPoint();
    public LandmarkPoint left_shoulder { get; set; } = new LandmarkPoint();
    public LandmarkPoint right_shoulder { get; set; } = new LandmarkPoint();
    public LandmarkPoint left_elbow { get; set; } = new LandmarkPoint();
    public LandmarkPoint right_elbow { get; set; } = new LandmarkPoint();
    public LandmarkPoint left_wrist { get; set; } = new LandmarkPoint();
    public LandmarkPoint right_wrist { get; set; } = new LandmarkPoint();
    public LandmarkPoint left_hip { get; set; } = new LandmarkPoint();
    public LandmarkPoint right_hip { get; set; } = new LandmarkPoint();
    public LandmarkPoint left_knee { get; set; } = new LandmarkPoint();
    public LandmarkPoint right_knee { get; set; } = new LandmarkPoint();
    public LandmarkPoint left_ankle { get; set; } = new LandmarkPoint();
    public LandmarkPoint right_ankle { get; set; } = new LandmarkPoint();
}

public class TestData
{
    public string image_path { get; set; } = "";
    public string image_name { get; set; } = "";
    public Landmarks landmarks { get; set; } = new Landmarks();
    public int total_landmarks { get; set; }
}

public class IrisData
{
    [LoadColumn(0)]
    public float SepalLength;

    [LoadColumn(1)]
    public float SepalWidth;

    [LoadColumn(2)]
    public float PetalLength;

    [LoadColumn(3)]
    public float PetalWidth;
}

public class ClusterPrediction
{
    [ColumnName("PredictedLabel")]
    public uint PredictedClusterId;

    [ColumnName("Score")]
    public float[]? Distances;
}