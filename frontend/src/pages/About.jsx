import { Fragment } from "react";

export default function About() {
    return (
        <main className="page information-page">
            <div className="page-heading">
                <h1>About <span>Our Project</span></h1>
                <p>Visual Product Similarity Search Engine</p>
            </div>
            <section className="information-card">
                <h2>Project Overview</h2>
                <p>
                    An AI-powered product retrieval system that finds visually and semantically similar fashion products
                    using image and text queries.
                </p>
                <div className="statistics-grid">
                    {[
                        ["44,434", "Products"], ["142", "Categories"],
                        ["2", "Feature Models"], ["5", "Maximum Results per Object"],
                    ].map(([value, label]) => (
                        <div className="stat-card" key={label}>
                            <strong>{value}</strong>
                            <span>{label}</span>
                        </div>
                    ))}
                </div>
            </section>
            <section className="information-card">
                <h2>System Workflow</h2>
                <div className="workflow">
                    {[
                        "Image / Text Input", "Input Validation and Preprocessing", "ResNet50 / CLIP Feature Extraction",
                        "L2 Normalization", "FAISS Flat / HNSW Search", "Filtering and Ranking",
                        "Top-5 Similar Products per Object or Query",
                    ].map((step, i) => (
                        <Fragment key={step}>
                            {i > 0 && <span>↓</span>}
                            <div>{step}</div>
                        </Fragment>
                    ))}
                </div>
                <p>
                    Keyword-based text search uses product metadata instead of image embeddings.
                    Multiple-object search uses Grounding DINO and CLIP before individual product retrieval.
                </p>
            </section>
            <section className="information-card">
                <h2>Technologies Used</h2>
                <div className="technology-grid">
                    {["Python", "PyTorch", "ResNet50", "CLIP", "Grounding DINO", "FAISS", "FastAPI",
                        "HTML", "CSS", "JavaScript", "Jinja2", "SerpAPI"].map(tech => (
                        <span key={tech}>{tech}</span>
                    ))}
                </div>
            </section>
        </main>
    );
}
