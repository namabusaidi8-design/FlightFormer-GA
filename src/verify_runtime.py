"""Run with python -m src.verify_runtime spark, shap or gpu."""
import json
import os
import platform
import sys


def spark_check():
    from pathlib import Path
    from pyspark.sql import SparkSession, Window, functions as F

    java = Path("data/temurin21/jdk-21.0.13.1+2-jre")
    if java.exists():
        os.environ["JAVA_HOME"] = str(java.resolve())
    os.environ["SPARK_LOCAL_IP"] = "127.0.0.1"
    spark = (SparkSession.builder.master("local[2]").appName("FlightFormerCheck")
             .config("spark.ui.enabled", "false")
             .config("spark.driver.bindAddress", "127.0.0.1")
             .config("spark.sql.shuffle.partitions", "2").getOrCreate())
    try:
        frame = spark.read.parquet("data/processed/flights.parquet")
        totals = {row.SPLIT: row["count"] for row in frame.groupBy("SPLIT").count().collect()}
        if totals != dict(train_transformer=2826677, ga_fit=1021396, ga_score=462871,
                          validation=483711, test=934540):
            raise ValueError(totals)
        window = Window.partitionBy(F.col("id") % 2).orderBy("id").rangeBetween(-30, -2)
        result = spark.range(6).withColumn("past", F.count("*").over(window)).orderBy("id")
        if [r.past for r in result.collect()] != [0, 0, 1, 1, 2, 2]:
            raise ValueError("Unexpected history window")
        return dict(spark=spark.version, master=spark.sparkContext.master, rows=totals,
                    java=spark.sparkContext._jvm.java.lang.System.getProperty("java.version"))
    finally:
        spark.stop()


def shap_check():
    import numpy as np
    import shap
    import sklearn
    import xgboost as xgb

    x = np.arange(120, dtype=np.float32).reshape(40, 3)
    y = (x[:, 0] > 60).astype(int)
    model = xgb.XGBClassifier(n_estimators=4, max_depth=2, n_jobs=1, random_state=42).fit(x, y)
    values = shap.TreeExplainer(model)(x)
    margins = model.predict(x, output_margin=True)
    np.testing.assert_allclose(values.base_values + values.values.sum(axis=1), margins, atol=1e-5)
    if not np.any(values.values):
        raise ValueError("Empty contributions")
    return dict(shap=shap.__version__, sklearn=sklearn.__version__, xgboost=xgb.__version__,
                additive_rows=len(x))


def gpu_check():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU attached. Select a GPU runtime before running this check.")
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats()
    layer = torch.nn.TransformerEncoderLayer(16, 4, 64, batch_first=True).cuda()
    optimizer = torch.optim.AdamW(layer.parameters(), lr=0.001)
    x = torch.randn(1024, 9, 16, device="cuda")
    before = layer.linear1.weight.detach().clone()
    loss = layer(x).abs().mean()
    loss.backward()
    optimizer.step()
    torch.cuda.synchronize()
    if not torch.isfinite(loss) or torch.equal(before, layer.linear1.weight):
        raise ValueError("GPU update failed")
    return dict(torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                gpu_bytes=torch.cuda.get_device_properties(0).total_memory,
                peak_bytes=torch.cuda.max_memory_allocated(), loss=loss.item())


if __name__ == "__main__":
    checks = {"spark": spark_check, "shap": shap_check, "gpu": gpu_check}
    print(json.dumps({"python": platform.python_version(), **checks[sys.argv[1]]()}, indent=2))
