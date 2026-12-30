
import { useEffect, useRef, useState } from "react";
import {
    UploadCloud, Image as ImageIcon, Sparkles, ArrowRight, X,
    Search, LoaderCircle, Clock3, PackageSearch, Link as LinkIcon,
    ImagePlus, WandSparkles, ShieldCheck, Zap, ScanSearch,
    MoveUpRight, Target, ChevronLeft, ChevronRight,
} from "lucide-react";
import api from "../api/axios";

function Home() {
    const [searchMode, setSearchMode] = useState("hnsw");
    const [searchType, setSearchType] = useState("upload");
    const [selectedImage, setSelectedImage] = useState(null);
    const [preview, setPreview] = useState(null);
    const [imageUrl, setImageUrl] = useState("");
    const [urlPreview, setUrlPreview] = useState("");
    const [urlError, setUrlError] = useState("");
    const [error, setError] = useState("");
    const [results, setResults] = useState([]);
    const [responseSeconds, setResponseSeconds] = useState(null);
    const [loading, setLoading] = useState(false);

    // Selected product details
    const [selectedProductIndex, setSelectedProductIndex] = useState(null);
    const productDetailsRef = useRef(null);

    useEffect(() => {
        return () => {
            if (preview) URL.revokeObjectURL(preview);
        };
    }, [preview]);

    // Scroll to product details whenever a product is selected
    useEffect(() => {
        if (selectedProductIndex !== null) {
            productDetailsRef.current?.scrollIntoView({
                behavior: "smooth",
                block: "start",
            });
        }
    }, [selectedProductIndex]);

    const clearResults = () => {
        setResults([]);
        setResponseSeconds(null);
        setError("");
        setSelectedProductIndex(null);
    };

    const handleImageChange = (event) => {
        const file = event.target.files?.[0];
        if (!file) return;

        clearResults();
        setUrlError("");

        if (!["image/jpeg", "image/png", "image/webp"].includes(file.type)) {
            setError("Please select a JPG, PNG or WEBP image.");
            event.target.value = "";
            return;
        }

        if (file.size > 10 * 1024 * 1024) {
            setError("Image size must be less than 10 MB.");
            event.target.value = "";
            return;
        }

        if (preview) URL.revokeObjectURL(preview);

        setSelectedImage(file);
        setPreview(URL.createObjectURL(file));
        setImageUrl("");
        setUrlPreview("");
        setError("");
    };

    const clearImage = () => {
        if (preview) URL.revokeObjectURL(preview);
        setSelectedImage(null);
        setPreview(null);
        clearResults();
    };

    const handleUrlChange = (value) => {
        setImageUrl(value);
        setUrlPreview("");
        setUrlError("");
        clearResults();
    };

    const handleUrlPreview = () => {
        setError("");

        try {
            const parsedUrl = new URL(imageUrl.trim());

            if (!["http:", "https:"].includes(parsedUrl.protocol)) {
                throw new Error("Invalid URL");
            }

            setUrlPreview(imageUrl.trim());
            setUrlError("");
            setSelectedImage(null);

            if (preview) URL.revokeObjectURL(preview);
            setPreview(null);
        } catch {
            setUrlError("Please enter a valid HTTP or HTTPS image URL.");
            setUrlPreview("");
        }
    };

    const clearUrl = () => {
        setImageUrl("");
        setUrlPreview("");
        setUrlError("");
        clearResults();
    };

    // Backend visual search
    const handleSearch = async () => {
        if (searchType === "upload" && !selectedImage) {
            setError("Please select an image first.");
            return;
        }

        if (searchType === "url" && !urlPreview) {
            setUrlError("Please enter and preview a valid image URL.");
            return;
        }

        setLoading(true);
        setError("");
        setResults([]);
        setResponseSeconds(null);
        setSelectedProductIndex(null);

        try {
            const formData = new FormData();

            if (searchType === "upload") {
                formData.append("file", selectedImage);
                formData.append("image_url", "");
            } else {
                formData.append("image_url", urlPreview);
            }

            formData.append("mode", searchMode);

            const response = await api.post("/api/search", formData, {
                headers: { "Content-Type": "multipart/form-data" },
            });

            setResults(response.data.results || []);
            setResponseSeconds(response.data.response_seconds);

            if (!response.data.results?.length) {
                setError("No similar products were found. Try another image.");
            }
        } catch (err) {
            console.error("Visual search failed:", err);
            setError(
                err.response?.data?.detail ||
                "Unable to search for similar products. Please try again."
            );
        } finally {
            setLoading(false);
        }
    };

    // Product details navigation
    const openProductDetails = (index) => {
        setSelectedProductIndex(index);
    };

    const closeProductDetails = () => {
        setSelectedProductIndex(null);
    };

    const showPreviousProduct = () => {
        setSelectedProductIndex((current) =>
            current > 0 ? current - 1 : results.length - 1
        );
    };

    const showNextProduct = () => {
        setSelectedProductIndex((current) =>
            current < results.length - 1 ? current + 1 : 0
        );
    };

    const hasSearchInput =
        searchType === "upload" ? !!selectedImage : !!urlPreview;

    return (
        <div className="mx-auto max-w-7xl pb-14">

            <style>{`
                @keyframes vfRise {
                    from { opacity: 0; transform: translateY(24px); }
                    to { opacity: 1; transform: translateY(0); }
                }

                @keyframes vfFloat {
                    0%, 100% { transform: translateY(0) rotate(-2deg); }
                    50% { transform: translateY(-12px) rotate(2deg); }
                }

                @keyframes vfBlob {
                    0%, 100% { transform: translate(0,0) scale(1); }
                    50% { transform: translate(15px,-12px) scale(1.08); }
                }

                @keyframes vfShine {
                    from { transform: translateX(-130%) rotate(15deg); }
                    to { transform: translateX(230%) rotate(15deg); }
                }

                .vf-rise {
                    animation: vfRise .7s cubic-bezier(.2,.7,.2,1) both;
                }

                .vf-delay-1 { animation-delay: .12s; }
                .vf-delay-2 { animation-delay: .23s; }
                .vf-delay-3 { animation-delay: .34s; }

                .vf-float {
                    animation: vfFloat 5s ease-in-out infinite;
                }

                .vf-blob {
                    animation: vfBlob 7s ease-in-out infinite;
                }

                .vf-shine {
                    position: relative;
                    overflow: hidden;
                }

                .vf-shine:after {
                    content: "";
                    position: absolute;
                    top: -30%;
                    left: 0;
                    width: 35%;
                    height: 160%;
                    background: linear-gradient(
                        90deg,
                        transparent,
                        rgba(255,255,255,.5),
                        transparent
                    );
                    transform: translateX(-130%) rotate(15deg);
                    pointer-events: none;
                }

                .vf-shine:hover:after {
                    animation: vfShine .8s ease;
                }

                .vf-product {
                    transition:
                        transform .35s ease,
                        box-shadow .35s ease,
                        border-color .35s ease;
                }

                .vf-product:hover {
                    transform: translateY(-7px);
                    box-shadow: 0 18px 40px rgba(99,102,241,.13);
                    border-color: #c4b5fd;
                }

                .vf-details {
                    scroll-margin-top: 100px;
                    animation: vfRise .45s ease both;
                }

                @media (prefers-reduced-motion: reduce) {
                    .vf-rise, .vf-float, .vf-blob, .vf-details {
                        animation: none;
                    }

                    .vf-product {
                        transition: none;
                    }
                }
            `}</style>

            {/* Hero section */}
            <section className="vf-rise relative overflow-hidden rounded-[30px] border border-violet-100 bg-gradient-to-br from-white via-[#f8f6ff] to-[#edf2ff] px-6 py-9 sm:px-10 sm:py-12 lg:px-14">

                <div className="vf-blob absolute -right-16 -top-20 h-64 w-64 rounded-full bg-violet-200/50 blur-3xl" />
                <div className="vf-blob absolute -bottom-24 left-1/3 h-64 w-64 rounded-full bg-blue-200/40 blur-3xl" />

                <div className="relative z-10 grid items-center gap-8 lg:grid-cols-[1.3fr_.7fr]">
                    <div>
                        <div className="mb-5 inline-flex items-center gap-2 rounded-full border border-violet-100 bg-white/80 px-4 py-2 text-xs font-bold tracking-wide text-violet-700 shadow-sm">
                            <Sparkles size={15} />
                            INTELLIGENT VISUAL DISCOVERY
                        </div>

                        <h1 className="max-w-2xl text-3xl font-extrabold leading-tight tracking-tight text-slate-900 sm:text-4xl lg:text-5xl">
                            Discover products
                            <span className="block bg-gradient-to-r from-violet-600 via-indigo-600 to-blue-500 bg-clip-text text-transparent">
                                beyond the ordinary.
                            </span>
                        </h1>

                        <p className="mt-5 max-w-xl text-sm leading-7 text-slate-500 sm:text-base">
                            See something you love? Upload a picture or paste an image link.
                            Our AI finds products that look similar.
                        </p>

                        <div className="mt-7 flex flex-wrap gap-3">
                            <div className="flex items-center gap-2 rounded-xl border border-white bg-white/80 px-3 py-2 text-xs font-medium text-slate-600 shadow-sm">
                                <Zap size={15} className="text-amber-500" />
                                Fast visual matching
                            </div>

                            <div className="flex items-center gap-2 rounded-xl border border-white bg-white/80 px-3 py-2 text-xs font-medium text-slate-600 shadow-sm">
                                <ShieldCheck size={15} className="text-emerald-500" />
                                Easy to use
                            </div>
                        </div>
                    </div>

                    <div className="relative hidden h-64 items-center justify-center lg:flex">
                        <div className="absolute h-52 w-52 rounded-full bg-violet-200/60 blur-3xl" />

                        <div className="vf-float relative flex h-48 w-48 items-center justify-center rounded-[38px] border border-white bg-white/80 shadow-[0_20px_60px_rgba(99,102,241,.15)] backdrop-blur-xl">
                            <div className="flex h-32 w-32 items-center justify-center rounded-[30px] bg-gradient-to-br from-violet-500 to-indigo-500 text-white shadow-xl shadow-violet-200">
                                <ScanSearch size={62} strokeWidth={1.5} />
                            </div>

                            <div className="absolute -right-8 top-5 rounded-xl border border-violet-100 bg-white px-3 py-2 text-xs font-semibold text-violet-700 shadow-lg">
                                AI powered ✨
                            </div>

                            <div className="absolute -bottom-5 -left-8 rounded-xl border border-blue-100 bg-white px-3 py-2 text-xs font-semibold text-blue-700 shadow-lg">
                                Find your match
                            </div>
                        </div>
                    </div>
                </div>
            </section>

            {/* Search panel */}
            <section className="vf-rise vf-delay-1 mt-8 rounded-[26px] border border-slate-200/80 bg-white p-5 shadow-[0_10px_40px_rgba(15,23,42,.04)] sm:p-8">

                <div className="mb-7 flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
                    <div>
                        <div className="mb-2 flex items-center gap-2 text-xs font-bold tracking-widest text-violet-600">
                            <Sparkles size={15} /> YOUR SEARCH STARTS HERE
                        </div>

                        <h2 className="text-2xl font-bold text-slate-900">
                            Visual Product Search
                        </h2>

                        <p className="mt-1 text-sm text-slate-500">
                            Choose your preferred way to search.
                        </p>
                    </div>

                    <div className="flex items-center gap-2 self-start rounded-full bg-emerald-50 px-3 py-2 text-xs font-semibold text-emerald-700">
                        <span className="h-2 w-2 rounded-full bg-emerald-500" />
                        Ready to discover
                    </div>
                </div>

                {/* Search tabs */}
                <div className="mb-7 grid grid-cols-2 gap-3 rounded-2xl bg-slate-50 p-2">
                    <button
                        type="button"
                        onClick={() => {
                            setSearchType("upload");
                            setError("");
                            setUrlError("");
                        }}
                        className={`flex items-center justify-center gap-2 rounded-xl px-3 py-3.5 text-sm font-semibold transition-all duration-300 ${searchType === "upload"
                            ? "bg-white text-violet-700 shadow-md ring-1 ring-violet-100"
                            : "text-slate-500 hover:bg-white/70 hover:text-slate-800"
                            }`}
                    >
                        <UploadCloud size={18} /> Upload Image
                    </button>

                    <button
                        type="button"
                        onClick={() => {
                            setSearchType("url");
                            setError("");
                        }}
                        className={`flex items-center justify-center gap-2 rounded-xl px-3 py-3.5 text-sm font-semibold transition-all duration-300 ${searchType === "url"
                            ? "bg-white text-violet-700 shadow-md ring-1 ring-violet-100"
                            : "text-slate-500 hover:bg-white/70 hover:text-slate-800"
                            }`}
                    >
                        <LinkIcon size={18} /> Image URL
                    </button>
                </div>

                {/* Image upload */}
                {searchType === "upload" && (
                    <div className="vf-rise">
                        <label
                            htmlFor="product-image"
                            className={`group flex min-h-64 cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed p-6 text-center transition-all duration-300 ${preview
                                ? "border-violet-300 bg-violet-50/40"
                                : "border-slate-200 bg-[#fafaff] hover:border-violet-300 hover:bg-violet-50/50"
                                }`}
                        >
                            {preview ? (
                                <div className="relative">
                                    <img
                                        src={preview}
                                        alt="Selected product"
                                        className="max-h-64 max-w-full rounded-xl object-contain shadow-md"
                                    />

                                    <button
                                        type="button"
                                        onClick={(event) => {
                                            event.preventDefault();
                                            clearImage();
                                        }}
                                        className="absolute -right-3 -top-3 rounded-full bg-slate-900 p-2 text-white shadow-lg transition hover:scale-110 hover:bg-red-500"
                                    >
                                        <X size={16} />
                                    </button>
                                </div>
                            ) : (
                                <>
                                    <div className="mb-5 flex h-16 w-16 items-center justify-center rounded-2xl bg-gradient-to-br from-violet-100 to-blue-100 text-violet-600 transition duration-300 group-hover:scale-110 group-hover:-rotate-3">
                                        <ImagePlus size={30} />
                                    </div>

                                    <h3 className="text-lg font-bold text-slate-800">
                                        Drop your image here
                                    </h3>

                                    <p className="mt-2 text-sm text-slate-500">
                                        Drag and drop or browse your device
                                    </p>

                                    <div className="mt-5 flex flex-wrap justify-center gap-2">
                                        {["JPG", "PNG", "WEBP", "MAX 10 MB"].map(format => (
                                            <span
                                                key={format}
                                                className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-[11px] font-semibold text-slate-500"
                                            >
                                                {format}
                                            </span>
                                        ))}
                                    </div>
                                </>
                            )}

                            <input
                                id="product-image"
                                type="file"
                                accept="image/jpeg,image/png,image/webp"
                                onChange={handleImageChange}
                                className="hidden"
                            />
                        </label>

                        {selectedImage && (
                            <div className="mt-4 flex items-center gap-3 rounded-xl border border-violet-100 bg-violet-50/60 p-4">
                                <ImageIcon className="shrink-0 text-violet-600" size={22} />

                                <div className="min-w-0">
                                    <p className="truncate text-sm font-semibold text-slate-800">
                                        {selectedImage.name}
                                    </p>

                                    <p className="text-xs text-slate-500">
                                        {(selectedImage.size / (1024 * 1024)).toFixed(2)} MB
                                    </p>
                                </div>

                                <button
                                    type="button"
                                    onClick={clearImage}
                                    className="ml-auto text-slate-400 transition hover:text-red-500"
                                >
                                    <X size={18} />
                                </button>
                            </div>
                        )}
                    </div>
                )}

                {/* Search method selection */}
                <div className="mb-7">
                    <div className="mb-4">
                        <div className="flex items-center gap-2">
                            <Zap size={17} className="text-violet-600" />
                            <h3 className="font-bold text-slate-800">
                                Choose Search Method
                            </h3>
                        </div>

                        <p className="mt-1 text-sm text-slate-500">
                            Select how you want AI to find similar products.
                        </p>
                    </div>

                    <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">

                        {/* Flat */}
                        <button
                            type="button"
                            onClick={() => setSearchMode("flat")}
                            className={`group relative rounded-2xl border-2 p-5 text-left transition-all duration-300 hover:-translate-y-1 ${searchMode === "flat"
                                ? "border-violet-500 bg-violet-50/70 shadow-lg shadow-violet-100"
                                : "border-slate-200 bg-white hover:border-violet-200 hover:shadow-md"
                                }`}
                        >
                            <div className="flex items-center justify-between">
                                <div className={`flex h-11 w-11 items-center justify-center rounded-xl ${searchMode === "flat"
                                    ? "bg-violet-600 text-white"
                                    : "bg-violet-100 text-violet-600"
                                    }`}>
                                    <Target size={22} />
                                </div>

                                <span className={`flex h-5 w-5 items-center justify-center rounded-full border-2 ${searchMode === "flat" ? "border-violet-600" : "border-slate-300"
                                    }`}>
                                    {searchMode === "flat" && (
                                        <span className="h-2.5 w-2.5 rounded-full bg-violet-600" />
                                    )}
                                </span>
                            </div>

                            <h4 className="mt-4 font-bold text-slate-900">
                                Flat Search
                            </h4>

                            <p className="mt-2 text-sm leading-6 text-slate-500">
                                Compares the query with every indexed vector to return exact nearest neighbours.
                            </p>

                            <div className="mt-4 flex items-center gap-2 text-xs font-semibold text-violet-700">
                                <ShieldCheck size={15} /> Accuracy focused
                            </div>

                            <span className="mt-3 inline-block rounded-full bg-violet-100 px-3 py-1 text-[11px] font-bold text-violet-700">
                                Exact search
                            </span>
                        </button>

                        {/* HNSW */}
                        <button
                            type="button"
                            onClick={() => setSearchMode("hnsw")}
                            className={`group relative rounded-2xl border-2 p-5 text-left transition-all duration-300 hover:-translate-y-1 ${searchMode === "hnsw"
                                ? "border-indigo-500 bg-indigo-50/70 shadow-lg shadow-indigo-100"
                                : "border-slate-200 bg-white hover:border-indigo-200 hover:shadow-md"
                                }`}
                        >
                            <div className="flex items-center justify-between">
                                <div className={`flex h-11 w-11 items-center justify-center rounded-xl ${searchMode === "hnsw"
                                    ? "bg-indigo-600 text-white"
                                    : "bg-indigo-100 text-indigo-600"
                                    }`}>
                                    <Zap size={22} />
                                </div>

                                <span className={`flex h-5 w-5 items-center justify-center rounded-full border-2 ${searchMode === "hnsw" ? "border-indigo-600" : "border-slate-300"
                                    }`}>
                                    {searchMode === "hnsw" && (
                                        <span className="h-2.5 w-2.5 rounded-full bg-indigo-600" />
                                    )}
                                </span>
                            </div>

                            <h4 className="mt-4 font-bold text-slate-900">
                                HNSW Search
                            </h4>

                            <p className="mt-2 text-sm leading-6 text-slate-500">
                                Uses a graph-based index to find similar vectors efficiently. Results are approximate.
                            </p>

                            <div className="mt-4 flex items-center gap-2 text-xs font-semibold text-indigo-700">
                                <Zap size={15} /> Speed focused
                            </div>

                            <span className="mt-3 inline-block rounded-full bg-indigo-100 px-3 py-1 text-[11px] font-bold text-indigo-700">
                                Approximate search
                            </span>
                        </button>
                    </div>

                    <div className="mt-4 rounded-xl border border-blue-100 bg-blue-50/70 p-4">
                        <div className="flex items-start gap-3">
                            <Sparkles size={18} className="mt-0.5 shrink-0 text-blue-600" />

                            <div>
                                <p className="text-sm font-semibold text-blue-900">
                                    {searchMode === "flat"
                                        ? "You selected accuracy-focused search."
                                        : "You selected speed-focused search."}
                                </p>

                                <p className="mt-1 text-xs leading-5 text-blue-700">
                                    {searchMode === "flat"
                                        ? "Flat compares against the full index. It can take longer on large datasets, but returns exact nearest neighbours according to the index metric."
                                        : "HNSW searches through a graph structure to find close matches efficiently. It is generally faster on large datasets, with a possibility of missing some exact nearest neighbours."}
                                </p>
                            </div>
                        </div>
                    </div>
                </div>

                {/* Image URL */}
                {searchType === "url" && (
                    <div className="vf-rise rounded-2xl border border-violet-100 bg-gradient-to-br from-[#faf9ff] to-[#f5f8ff] p-5 sm:p-7">
                        <div className="mb-5 flex items-center gap-3">
                            <div className="flex h-12 w-12 items-center justify-center rounded-xl bg-white text-violet-600 shadow-sm">
                                <LinkIcon size={22} />
                            </div>

                            <div>
                                <h3 className="font-bold text-slate-800">
                                    Paste an image link
                                </h3>
                                <p className="mt-1 text-xs text-slate-500">
                                    Use a direct link to an online product image.
                                </p>
                            </div>
                        </div>

                        <label htmlFor="image-url" className="mb-2 block text-sm font-semibold text-slate-700">
                            Image URL
                        </label>

                        <div className="flex flex-col gap-3 sm:flex-row">
                            <div className="relative flex-1">
                                <LinkIcon size={18} className="absolute left-4 top-1/2 -translate-y-1/2 text-slate-400" />

                                <input
                                    id="image-url"
                                    type="url"
                                    value={imageUrl}
                                    onChange={event => handleUrlChange(event.target.value)}
                                    onKeyDown={event => {
                                        if (event.key === "Enter") handleUrlPreview();
                                    }}
                                    placeholder="https://example.com/product-image.jpg"
                                    className="w-full rounded-xl border border-slate-200 bg-white py-3.5 pl-11 pr-4 text-sm outline-none transition focus:border-violet-400 focus:ring-4 focus:ring-violet-100"
                                />
                            </div>

                            <button
                                type="button"
                                onClick={handleUrlPreview}
                                className="flex items-center justify-center gap-2 rounded-xl bg-white px-5 py-3 text-sm font-semibold text-violet-700 shadow-sm ring-1 ring-violet-100 transition hover:-translate-y-0.5 hover:shadow-md"
                            >
                                <ImageIcon size={17} /> Preview Image
                            </button>
                        </div>

                        {urlError && (
                            <p className="mt-3 text-sm text-red-600">{urlError}</p>
                        )}

                        {urlPreview && (
                            <div className="mt-6 rounded-xl border border-violet-100 bg-white p-4 shadow-sm">
                                <div className="mb-3 flex items-center justify-between">
                                    <span className="text-sm font-semibold text-slate-700">
                                        Image preview
                                    </span>

                                    <button
                                        type="button"
                                        onClick={clearUrl}
                                        className="flex items-center gap-1 text-xs font-semibold text-red-500 hover:text-red-700"
                                    >
                                        <X size={15} /> Remove
                                    </button>
                                </div>

                                <img
                                    src={urlPreview}
                                    alt="Image URL preview"
                                    onError={() => {
                                        setUrlPreview("");
                                        setUrlError("Unable to load this image. Please check the link.");
                                    }}
                                    className="mx-auto max-h-64 max-w-full rounded-xl object-contain"
                                />

                                <p className="mt-3 break-all text-xs text-slate-400">
                                    {urlPreview}
                                </p>
                            </div>
                        )}
                    </div>
                )}

                {error && (
                    <div className="mt-4 rounded-xl border border-red-100 bg-red-50 px-4 py-3 text-sm text-red-600">
                        {error}
                    </div>
                )}

                {/* Search button */}
                <div className="mt-6 flex flex-col items-center justify-between gap-4 sm:flex-row">
                    <p className="text-xs text-slate-400">
                        <ShieldCheck size={14} className="mr-1 inline text-emerald-500" />
                        Supported formats: JPG, PNG and WEBP
                    </p>

                    <button
                        type="button"
                        onClick={handleSearch}
                        disabled={loading || !hasSearchInput}
                        className="vf-shine group flex w-full items-center justify-center gap-3 rounded-xl bg-gradient-to-r from-violet-600 to-indigo-600 px-7 py-3.5 text-sm font-bold text-white shadow-lg shadow-violet-200 transition duration-300 hover:-translate-y-1 hover:shadow-xl hover:shadow-violet-200 disabled:cursor-not-allowed disabled:opacity-50 disabled:hover:translate-y-0 sm:w-auto"
                    >
                        {loading ? (
                            <>
                                <LoaderCircle size={19} className="animate-spin" />
                                Finding products...
                            </>
                        ) : (
                            <>
                                <Search size={18} />
                                Search Similar Products
                                <ArrowRight size={18} className="transition group-hover:translate-x-1" />
                            </>
                        )}
                    </button>
                </div>
            </section>

            {/* Search results */}
            {results.length > 0 && (
                <section className="vf-rise mt-10">
                    <div className="mb-6 flex flex-col justify-between gap-3 sm:flex-row sm:items-end">
                        <div>
                            <div className="mb-2 flex items-center gap-2 text-xs font-bold tracking-widest text-violet-600">
                                <Sparkles size={15} /> YOUR DISCOVERIES
                            </div>

                            <h2 className="text-2xl font-bold text-slate-900">
                                Similar Products Found
                            </h2>

                            <p className="mt-1 text-sm text-slate-500">
                                Found {results.length} visually similar products.
                            </p>
                        </div>

                        {responseSeconds !== null && (
                            <div className="flex items-center gap-2 self-start rounded-xl border border-slate-200 bg-white px-4 py-3 text-sm text-slate-600 shadow-sm">
                                <Clock3 size={17} className="text-violet-600" />
                                Search time: {responseSeconds}s
                            </div>
                        )}
                    </div>

                    <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-5">
                        {results.map((product, index) => (
                            <button
                                type="button"
                                key={product.product_id ?? index}
                                onClick={() => openProductDetails(index)}
                                className="vf-product overflow-hidden rounded-2xl border border-slate-200 bg-white text-left shadow-sm focus:outline-none focus:ring-2 focus:ring-violet-500"
                                aria-label={`View details for ${product.display_name || "product"}`}
                            >
                                <div className="relative flex h-56 items-center justify-center overflow-hidden bg-gradient-to-br from-slate-50 to-violet-50/50 p-3">
                                    {product.image_url ? (
                                        <img
                                            src={product.image_url}
                                            alt={product.display_name || "Similar product"}
                                            className="h-full w-full object-contain transition duration-500 hover:scale-110"
                                            loading="lazy"
                                        />
                                    ) : (
                                        <PackageSearch size={40} className="text-slate-300" />
                                    )}

                                    <span className="absolute left-3 top-3 rounded-lg border border-white bg-white/90 px-2.5 py-1 text-[10px] font-bold text-violet-700 shadow-sm">
                                        MATCH #{index + 1}
                                    </span>

                                    <span className="absolute right-3 top-3 rounded-full bg-white/90 p-2 text-violet-600 shadow-sm">
                                        <MoveUpRight size={15} />
                                    </span>
                                </div>

                                <div className="p-4">
                                    <h3 className="line-clamp-2 text-sm font-bold text-slate-800">
                                        {product.display_name || `Product ${product.product_id}`}
                                    </h3>

                                    {product.category && (
                                        <p className="mt-2 text-xs font-semibold text-violet-600">
                                            {product.category}
                                        </p>
                                    )}

                                    {product.description && (
                                        <p className="mt-2 line-clamp-2 text-xs leading-5 text-slate-500">
                                            {product.description}
                                        </p>
                                    )}

                                    <div className="mt-4 flex items-center justify-between border-t border-slate-100 pt-3 text-xs font-semibold text-violet-600">
                                        <span>View details</span>
                                        <MoveUpRight size={15} />
                                    </div>
                                </div>
                            </button>
                        ))}
                    </div>
                </section>
            )}

            {/* Inline Product Details */}
            {selectedProductIndex !== null && results[selectedProductIndex] && (
                <section
                    ref={productDetailsRef}
                    className="vf-details mt-10 scroll-mt-24"
                >
                    <div className="mb-5 flex flex-col justify-between gap-3 sm:flex-row sm:items-center">
                        <div>
                            <div className="mb-2 flex items-center gap-2 text-xs font-bold tracking-widest text-violet-600">
                                <PackageSearch size={16} />
                                PRODUCT INFORMATION
                            </div>

                            <h2 className="text-2xl font-bold text-slate-900">
                                Product Details
                            </h2>

                            <p className="mt-1 text-sm text-slate-500">
                                Explore the selected similar product.
                            </p>
                        </div>

                        <button
                            type="button"
                            onClick={closeProductDetails}
                            className="flex items-center gap-2 self-start rounded-xl border border-slate-200 bg-white px-4 py-2.5 text-sm font-semibold text-slate-600 transition hover:border-red-200 hover:bg-red-50 hover:text-red-500"
                        >
                            <X size={17} />
                            Close Details
                        </button>
                    </div>

                    {(() => {
                        const product = results[selectedProductIndex];

                        return (
                            <div className="overflow-hidden rounded-3xl border border-violet-100 bg-white shadow-[0_15px_50px_rgba(99,102,241,.10)]">
                                <div className="grid md:grid-cols-2">

                                    {/* Large product image */}
                                    <div className="flex min-h-[350px] items-center justify-center bg-gradient-to-br from-violet-50 to-blue-50 p-8 sm:min-h-[450px]">
                                        {product.image_url ? (
                                            <img
                                                src={product.image_url}
                                                alt={product.display_name || "Product image"}
                                                className="max-h-[450px] w-full rounded-2xl object-contain transition duration-500 hover:scale-105"
                                            />
                                        ) : (
                                            <PackageSearch
                                                size={90}
                                                className="text-violet-300"
                                            />
                                        )}
                                    </div>

                                    {/* Product information */}
                                    <div className="flex flex-col justify-center p-7 sm:p-10">
                                        <span className="mb-4 w-fit rounded-full bg-violet-100 px-3 py-1.5 text-xs font-bold text-violet-700">
                                            MATCH #{selectedProductIndex + 1}
                                        </span>

                                        <h2 className="text-2xl font-extrabold leading-tight text-slate-900 sm:text-3xl">
                                            {product.display_name || `Product ${product.product_id}`}
                                        </h2>

                                        {product.category && (
                                            <p className="mt-3 w-fit rounded-lg bg-indigo-50 px-3 py-2 text-sm font-semibold text-indigo-700">
                                                {product.category}
                                            </p>
                                        )}


                                        <div className="mt-6 rounded-xl border border-slate-100 bg-slate-50 p-4">
                                            <p className="text-xs font-semibold text-slate-400">
                                                PRODUCT ID
                                            </p>

                                            <p className="mt-1 break-all text-sm font-bold text-slate-700">
                                                {product.product_id ?? "Not available"}
                                            </p>
                                        </div>

                                        {/* Previous and Next */}
                                        <div className="mt-8 flex items-center justify-between gap-3">
                                            <button
                                                type="button"
                                                onClick={showPreviousProduct}
                                                disabled={results.length <= 1}
                                                className="flex items-center gap-2 rounded-xl border border-slate-200 px-4 py-3 text-sm font-semibold text-slate-600 transition hover:border-violet-300 hover:bg-violet-50 disabled:cursor-not-allowed disabled:opacity-40"
                                            >
                                                <ChevronLeft size={18} />
                                                Previous
                                            </button>

                                            <span className="text-xs font-semibold text-slate-400">
                                                {selectedProductIndex + 1} / {results.length}
                                            </span>

                                            <button
                                                type="button"
                                                onClick={showNextProduct}
                                                disabled={results.length <= 1}
                                                className="flex items-center gap-2 rounded-xl bg-gradient-to-r from-violet-600 to-indigo-600 px-4 py-3 text-sm font-semibold text-white shadow-md transition hover:-translate-y-0.5 hover:shadow-lg disabled:cursor-not-allowed disabled:opacity-40"
                                            >
                                                Next
                                                <ChevronRight size={18} />
                                            </button>
                                        </div>
                                    </div>
                                </div>
                            </div>
                        );
                    })()}
                </section>
            )}

            {/* How it works */}
            <section className="vf-rise vf-delay-2 mt-10">
                <div className="mb-5">
                    <p className="text-xs font-bold tracking-widest text-violet-600">
                        DISCOVER IN THREE STEPS
                    </p>

                    <h2 className="mt-2 text-xl font-bold text-slate-900">
                        A smarter way to find products
                    </h2>
                </div>

                <div className="grid grid-cols-1 gap-5 md:grid-cols-3">
                    {[
                        {
                            number: "01",
                            icon: ImagePlus,
                            title: "Choose an image",
                            description: "Upload a product photo or paste an image URL."
                        },
                        {
                            number: "02",
                            icon: WandSparkles,
                            title: "AI analyses it",
                            description: "The image is converted into visual features."
                        },
                        {
                            number: "03",
                            icon: Search,
                            title: "Discover matches",
                            description: "Explore visually similar products from our collection."
                        },
                    ].map(item => {
                        const Icon = item.icon;

                        return (
                            <div
                                key={item.number}
                                className="vf-product rounded-2xl border border-slate-200 bg-white p-6 shadow-sm"
                            >
                                <div className="flex items-center justify-between">
                                    <div className="flex h-12 w-12 items-center justify-center rounded-xl bg-gradient-to-br from-violet-100 to-blue-100 text-violet-600">
                                        <Icon size={23} />
                                    </div>

                                    <span className="text-sm font-extrabold text-violet-200">
                                        {item.number}
                                    </span>
                                </div>

                                <h3 className="mt-5 font-bold text-slate-900">
                                    {item.title}
                                </h3>

                                <p className="mt-2 text-sm leading-6 text-slate-500">
                                    {item.description}
                                </p>
                            </div>
                        );
                    })}
                </div>
            </section>
        </div>
    );
}

export default Home;
