using System;
using System.IO;
using System.Collections;
using System.Collections.Generic;
using UnityEngine;
using Microsoft.ML;
using Microsoft.ML.Data;

// 简单的 ML.NET 多分类示例（Iris）
// 使用方法：把 CSV 放到 Assets/StreamingAssets/iris.csv，然后运行 Unity 场景。
public class MLTest : MonoBehaviour
{
    // CSV 文件相对于项目的路径（放在 StreamingAssets）
    private string csvRelativePath = "StreamingAssets/iris.csv";

    // 在 Inspector 中设置要验证的数据，格式："SepalLength,SepalWidth,PetalLength,PetalWidth[,ExpectedLabel]"
    // 例如: "5.1,3.5,1.4,0.2,Setosa" 或不带标签: "5.1,3.5,1.4,0.2"
    public string validationInput = "5.1,3.5,1.4,0.2,Setosa";

    // Start is called before the first frame update
    void Start()
    {
        // 启动训练流程（在 Unity 编辑器或运行时都可）
        try
        {
            // 首先尝试加载已保存的模型；若不存在则先训练并保存再加载。
            string modelPath = Path.Combine(Application.persistentDataPath, "irisModel.zip");
            var mlContext = new MLContext(seed: 0);
            if (File.Exists(modelPath))
            {
                Debug.Log($"Found existing model at: {modelPath}. Loading and validating input.");
                LoadModelAndValidate(mlContext, modelPath);
            }
            else
            {
                Debug.Log("No saved model found — training a new model (this may take a moment)...");
                TrainEvaluateAndSave();
                // 训练后重新加载并验证
                mlContext = new MLContext(seed: 0);
                if (File.Exists(modelPath))
                {
                    LoadModelAndValidate(mlContext, modelPath);
                }
                else
                {
                    Debug.LogError("Model training completed but model file not found.");
                }
            }
        }
        catch (Exception ex)
        {
            Debug.LogError($"ML pipeline failed: {ex}");
        }
    }

    // Update is called once per frame
    void Update()
    {

    }

    // 数据输入类：对应 CSV 的列
    public class IrisData
    {
        [LoadColumn(0)] public float SepalLength;
        [LoadColumn(1)] public float SepalWidth;
        [LoadColumn(2)] public float PetalLength;
        [LoadColumn(3)] public float PetalWidth;
        [LoadColumn(4)] public string Label;
    }

    // 预测输出类
    public class IrisPrediction
    {
        [ColumnName("PredictedLabel")] public string PredictedLabel;
    }

    // 训练、评估并保存模型
    private void TrainEvaluateAndSave()
    {
        // contract:
        // - input: CSV with header: SepalLength,SepalWidth,PetalLength,PetalWidth,Label
        // - output: logged evaluation metrics and saved model file
        // - errors: logged via Debug.LogError

        var mlContext = new MLContext(seed: 0);

        // 解析 CSV 路径
        string dataPath = Path.Combine(Application.dataPath, csvRelativePath);
        if (!File.Exists(dataPath))
        {
            Debug.LogError($"CSV not found at: {dataPath}\nPut your iris.csv into Assets/StreamingAssets/ (see README)");
            return;
        }

        // 加载数据
        IDataView data = mlContext.Data.LoadFromTextFile<IrisData>(path: dataPath, hasHeader: true, separatorChar: ',');

        // 划分训练/测试
        var split = mlContext.Data.TrainTestSplit(data, testFraction: 0.2);

        // 构建管线：将 Label 映射为 key, 合并特征, 训练多分类模型, 把预测 key 转回原始标签
        var pipeline = mlContext.Transforms.Conversion.MapValueToKey("Label")
            .Append(mlContext.Transforms.Concatenate("Features", "SepalLength", "SepalWidth", "PetalLength", "PetalWidth"))
            .Append(mlContext.MulticlassClassification.Trainers.SdcaMaximumEntropy(labelColumnName: "Label", featureColumnName: "Features"))
            .Append(mlContext.Transforms.Conversion.MapKeyToValue("PredictedLabel"));

        // 训练
        var model = pipeline.Fit(split.TrainSet);

        // 评估
        var predictions = model.Transform(split.TestSet);
        var metrics = mlContext.MulticlassClassification.Evaluate(predictions, labelColumnName: "Label", predictedLabelColumnName: "PredictedLabel");

    Debug.Log($"MacroAccuracy: {metrics.MacroAccuracy:F4}");
    Debug.Log($"MicroAccuracy: {metrics.MicroAccuracy:F4}");
    Debug.Log($"LogLoss: {metrics.LogLoss:F4}");

        // 保存模型到持久路径
        string modelPath = Path.Combine(Application.persistentDataPath, "irisModel.zip");
        mlContext.Model.Save(model, data.Schema, modelPath);
    Debug.Log($"Model saved to: {modelPath}");

        // 简单预测示例
        var predEngine = mlContext.Model.CreatePredictionEngine<IrisData, IrisPrediction>(model);
        var sample = new IrisData { SepalLength = 5.1f, SepalWidth = 3.5f, PetalLength = 1.4f, PetalWidth = 0.2f };
        var pred = predEngine.Predict(sample);
    Debug.Log($"Sample predicted label: {pred.PredictedLabel}");
    }

    // 加载模型并对 validationInput 进行验证，测量耗时并在 Console 输出结果
    private void LoadModelAndValidate(MLContext mlContext, string modelPath)
    {
        if (!File.Exists(modelPath))
        {
            Debug.LogError($"Model file not found: {modelPath}");
            return;
        }

        DataViewSchema modelSchema;
        ITransformer loadedModel;
        using (var stream = File.OpenRead(modelPath))
        {
            loadedModel = mlContext.Model.Load(stream, out modelSchema);
        }

        var predEngine = mlContext.Model.CreatePredictionEngine<IrisData, IrisPrediction>(loadedModel);

        try
        {
            // 解析 validationInput
            var parts = validationInput.Split(new[] { ',' }, StringSplitOptions.RemoveEmptyEntries);
            if (parts.Length < 4)
            {
                Debug.LogError($"validationInput 格式错误，应至少包含四个特征，当前值: '{validationInput}'");
                return;
            }

            // 兼容性：在 Unity 的 C# 版本里，先声明 out 参数变量再调用 TryParse
            float sLen, sWid, pLen, pWid;
            bool ok0 = float.TryParse(parts[0].Trim(), out sLen);
            bool ok1 = float.TryParse(parts[1].Trim(), out sWid);
            bool ok2 = float.TryParse(parts[2].Trim(), out pLen);
            bool ok3 = float.TryParse(parts[3].Trim(), out pWid);
            bool okParse = ok0 && ok1 && ok2 && ok3;

            if (!okParse)
            {
                Debug.LogError($"无法解析 validationInput 为浮点数：'{validationInput}'");
                return;
            }

            string expected = parts.Length >= 5 ? parts[4].Trim() : null;

            var sample = new IrisData { SepalLength = sLen, SepalWidth = sWid, PetalLength = pLen, PetalWidth = pWid };

            var sw = System.Diagnostics.Stopwatch.StartNew();
            var prediction = predEngine.Predict(sample);
            sw.Stop();

            Debug.Log($"Validation input: {validationInput}");
            Debug.Log($"Predicted label: {prediction.PredictedLabel}");
            Debug.Log($"Elapsed (ms): {sw.Elapsed.TotalMilliseconds:F3}");

            if (!string.IsNullOrEmpty(expected))
            {
                bool correct = string.Equals(expected, prediction.PredictedLabel, StringComparison.OrdinalIgnoreCase);
                Debug.Log($"Expected: {expected} — Correct: {correct}");
            }
        }
        catch (Exception ex)
        {
            Debug.LogError($"Validation failed: {ex.Message}\n{ex.StackTrace}");
        }
    }
}
