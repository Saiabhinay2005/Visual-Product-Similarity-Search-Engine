import { useState } from "react";

export default function Sidebar({ options, optionsError, source, queryType, model, searchMode, filters, onChange, onReset }) {
    const [query, setQuery] = useState("");
    const online = source === "online";
    const keyword = queryType === "text" && model === "resnet50";
    const term = query.trim().toLowerCase();
    const categories = options?.categories ?? [];
    const matches = categories.filter(item => item.toLowerCase().includes(term));

    return (
        <aside className="sidebar">
            <h2>Search Options</h2>
            <div className="form-group">
                <label htmlFor="source">Search Source</label>
                <select id="source" value={source} onChange={onChange}>
                    <option value="local">Local Catalogue</option>
                    <option value="online">Online Products</option>
                </select>
                {online && <small>Online search sends your query to an external provider and may use API credits.</small>}
            </div>
            <div className="form-group">
                <label>Search Mode</label>
                {[["image", "Image"], ["text", "Text"], ["combined", "Image + Text"]].map(([value, label]) => (
                    <label className="radio-option" key={value}>
                        <input type="radio" name="search_type" value={value} checked={queryType === value} onChange={onChange} />
                        {label}
                    </label>
                ))}
            </div>
            <div className="form-group" hidden={online}>
                <label htmlFor="model">Feature Model</label>
                <select id="model" value={model} disabled={queryType === "combined"} onChange={onChange}>
                    <option value="resnet50">ResNet50 (2048-d)</option>
                    <option value="clip">CLIP (512-d)</option>
                </select>
                <small id="model-hint">{queryType === "combined" ? "Combined search requires CLIP." :
                    keyword ? "Uses keyword-based metadata search." : ""}</small>
            </div>
            <div className="form-group" hidden={online || keyword}>
                <label>Search Index</label>
                {["hnsw", "flat"].map(value => (
                    <label className="radio-option" key={value}>
                        <input type="radio" name="mode" value={value} checked={searchMode === value} onChange={onChange} />
                        {value === "flat" ? "Flat" : "HNSW"}
                    </label>
                ))}
            </div>
            <div className="sidebar-divider" />
            <div hidden={online}>
                <h2>Filters</h2>
                {optionsError && <p role="alert">{optionsError}</p>}
                <div className="form-group">
                    <label htmlFor="category">Category</label>
                    <input type="search" id="category-search" aria-label="Search category options" placeholder="Search categories..."
                        value={query} onChange={event => setQuery(event.target.value)} />
                    <small id="category-message" role="status">{term && !matches.length ? "No matching categories." : ""}</small>
                    <select id="category" value={filters.category} onChange={onChange} disabled={!options}>
                        <option value="">All Categories</option>
                        {categories.filter(item => item === filters.category || matches.includes(item)).map(item => (
                            <option key={item}>{item}</option>
                        ))}
                    </select>
                </div>
                {["color", "gender"].map(key => (
                    <div key={key} className="form-group">
                        <label htmlFor={key}>{key === "color" ? "Color" : "Gender"}</label>
                        <select id={key} value={filters[key]} onChange={onChange} disabled={!options}>
                            <option value="">{key === "color" ? "All Colors" : "All Genders"}</option>
                            {options?.[key + "s"]?.map(item => (
                                <option value={item} key={item}>{item.replace(/\b\w/g, letter => letter.toUpperCase())}</option>
                            ))}
                        </select>
                    </div>
                ))}
            </div>
            <button type="submit" id="search-button" className="primary-button">Search Similar Products</button>
            <button type="button" id="reset-button" className="secondary-button" onClick={() => { setQuery(""); onReset(); }}>Reset</button>
        </aside>
    );
}
