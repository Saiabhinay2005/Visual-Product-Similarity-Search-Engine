import { useState } from "react";
import api from "../api/axios";

const percent = value => (100 * value).toFixed(2) + "%";

export default function ModelComparison({ comparison, loading }) {
    const [model, setModel] = useState("resnet50");
    const [index, setIndex] = useState("hnsw");
    const [matrixStatus, setMatrixStatus] = useState("loading");
    const matrix = api.getUri({ url: `/static/matrices/${model}_${index}.png` });

    const rows = [];
    if (comparison?.length === 2) {
        const indexes = comparison.flatMap(result => [result.flat, result.hnsw]);
        rows.push(
            ["Embedding Dimensions", comparison.flatMap(result => [result.dimensions, result.dimensions])],
            ["Top-1 Category Accuracy", indexes.map(item => percent(item.top1_category))],
            ["Precision@5", indexes.map(item => percent(item.precision_at_k))],
            ["Recall@5", indexes.map(item => percent(item.recall_at_k))],
            ["ANN Recall@5", comparison.flatMap(result => ["Exact baseline", percent(result.ann_recall_at_k)])],
            ["Average Search Time", indexes.map(item => item.mean_ms.toFixed(4) + " ms")],
            ["P95 Search Time", indexes.map(item => item.p95_ms.toFixed(4) + " ms")],
            // V2 reports full catalogue sizes separately from the evaluation gallery.
            ["Full Catalogue Index Size", ["347.14 MiB", "358.68 MiB", "86.79 MiB", "98.32 MiB"]],
        );
    }

    return (
        <main className="page information-page">
            <div className="page-heading">
                <h1>Model <span>Comparison</span></h1>
                <p>Compare retrieval quality and search performance across models and indexes.</p>
            </div>
            <section className="information-card">
                <h2>Evaluation Results</h2>
                {rows.length ? (
                    <>
                        <div className="table-container">
                            <table className="comparison-table">
                                <thead>
                                    <tr>
                                        {["Metric", "ResNet50 Flat", "ResNet50 HNSW", "CLIP Flat", "CLIP HNSW"].map(label => (
                                            <th key={label} scope="col">{label}</th>
                                        ))}
                                    </tr>
                                </thead>
                                <tbody>
                                    {rows.map(([label, values]) => (
                                        <tr key={label}>
                                            <td>{label}</td>
                                            {values.map((value, i) => <td key={i}>{value}</td>)}
                                        </tr>
                                    ))}
                                </tbody>
                            </table>
                        </div>
                        <p className="metric-note">
                            Duplicate-aware evaluation on {comparison[0].queries.toLocaleString("en-US")} test images
                            and {comparison[0].gallery.toLocaleString("en-US")} gallery products.
                            Relevance uses category labels. Latency covers unrestricted vector search only.
                            Visual similarity requires separate review.
                        </p>
                    </>
                ) : <p className="metric-note">{loading ? "Loading evaluation results..." : "Evaluation results are unavailable."}</p>}
            </section>
            <section className="information-card">
                <h2>Confusion Matrices</h2>
                <div className="matrix-controls">
                    <div className="form-group">
                        <label htmlFor="matrix-model">Model</label>
                        <select id="matrix-model" value={model} onChange={event => {
                            setModel(event.target.value);
                            setMatrixStatus("loading");
                        }}>
                            <option value="resnet50">ResNet50</option>
                            <option value="clip">CLIP</option>
                        </select>
                    </div>
                    <div className="form-group">
                        <label htmlFor="matrix-index">Index</label>
                        <select id="matrix-index" value={index} onChange={event => {
                            setIndex(event.target.value);
                            setMatrixStatus("loading");
                        }}>
                            <option value="hnsw">HNSW</option>
                            <option value="flat">Flat</option>
                        </select>
                    </div>
                </div>
                {matrixStatus === "loading" && <p id="matrix-message">Loading confusion matrix...</p>}
                {matrixStatus === "error" && <p id="matrix-message">Confusion matrix image is not available.</p>}
                <img className="confusion-matrix" key={matrix} src={matrix} alt="Model confusion matrix"
                    hidden={matrixStatus !== "ready"} onLoad={() => setMatrixStatus("ready")}
                    onError={() => setMatrixStatus("error")} />
            </section>
        </main>
    );
}
