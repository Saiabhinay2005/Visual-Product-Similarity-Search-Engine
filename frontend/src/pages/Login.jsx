
import { useState, useEffect } from "react";
import { Link, useNavigate } from "react-router-dom";
import { useAuth } from "../context/AuthContext";
import {
    Eye, EyeOff, ScanSearch, ArrowRight, Sparkles,
    LoaderCircle, AlertCircle, Check, X, ShieldCheck,
    Search, Zap
} from "lucide-react";
import api from "../api/axios";

function Login() {
    const navigate = useNavigate();
    const { refreshUser } = useAuth();

    const [formData, setFormData] = useState({
        email: "",
        password: "",
    });
    const [showPassword, setShowPassword] = useState(false);
    const [loading, setLoading] = useState(false);
    const [toast, setToast] = useState(null);

    useEffect(() => {
        if (!toast) return;
        const timer = setTimeout(() => setToast(null), 3500);
        return () => clearTimeout(timer);
    }, [toast]);

    const showNotification = (type, message) => {
        setToast({ type, message, id: Date.now() });
    };

    const handleChange = (e) => {
        setFormData((previous) => ({
            ...previous,
            [e.target.name]: e.target.value,
        }));
    };

    const handleSubmit = async (e) => {
        e.preventDefault();

        try {
            setLoading(true);

            await api.post("/api/auth/login", {
                email: formData.email.trim(),
                password: formData.password,
            });

            const user = await refreshUser();

            if (!user) {
                showNotification("error", "Unable to verify your login session.");
                return;
            }

            showNotification("success", `Welcome back, ${user.full_name || "User"}!`);
            setTimeout(() => navigate("/"), 900);
        } catch (err) {
            console.error("Login error:", err);

            const detail = err.response?.data?.detail;
            const message = typeof detail === "string"
                ? detail
                : Array.isArray(detail)
                    ? detail.map((item) => item.msg || "Invalid input").join(", ")
                    : err.request
                        ? "Cannot connect to the server. Check whether FastAPI is running."
                        : "Something went wrong. Please try again.";

            showNotification("error", message);
        } finally {
            setLoading(false);
        }
    };

    return (
        <div className="min-h-screen flex bg-[#f8f9ff]">

            {/* Notification */}
            {toast && (
                <div
                    key={toast.id}
                    role="alert"
                    className="fixed top-5 right-5 z-[100] w-[calc(100%-2.5rem)] sm:w-[370px] vf-auth-card"
                >
                    <div className="flex items-start gap-3 p-4 rounded-2xl bg-white border border-slate-200 shadow-2xl">
                        <div className={`w-10 h-10 rounded-xl flex items-center justify-center shrink-0 ${toast.type === "success"
                            ? "bg-emerald-50 text-emerald-600"
                            : "bg-red-50 text-red-600"
                            }`}>
                            {toast.type === "success"
                                ? <Check size={20} />
                                : <AlertCircle size={20} />}
                        </div>

                        <div className="flex-1">
                            <p className="text-sm font-bold text-slate-900">
                                {toast.type === "success" ? "Success" : "Login failed"}
                            </p>
                            <p className="text-sm text-slate-500 mt-1">{toast.message}</p>
                        </div>

                        <button
                            type="button"
                            onClick={() => setToast(null)}
                            aria-label="Close notification"
                        >
                            <X size={18} className="text-slate-400 hover:text-slate-700" />
                        </button>
                    </div>
                </div>
            )}

            {/* Left visual section */}
            <section className="hidden lg:flex lg:w-[52%] relative overflow-hidden bg-[#111323] text-white flex-col justify-between px-12 py-10 xl:px-16 xl:py-12">

                <div className="absolute -top-40 -left-32 w-[500px] h-[500px] rounded-full bg-violet-600/25 blur-[120px] animate-pulse" />
                <div className="absolute -bottom-40 -right-20 w-[500px] h-[500px] rounded-full bg-indigo-500/20 blur-[130px]" />
                <div className="absolute top-[38%] right-[10%] w-40 h-40 rounded-full border border-white/5" />

                <div className="relative z-10">

                    {/* Logo */}
                    <Link to="/login" className="inline-flex items-center gap-3 group">
                        <div className="w-12 h-12 rounded-2xl bg-gradient-to-br from-violet-500 to-indigo-600 flex items-center justify-center shadow-lg shadow-indigo-950/40 group-hover:rotate-6 transition duration-300">
                            <ScanSearch size={25} />
                        </div>
                        <span className="text-2xl font-extrabold tracking-tight">VisualFind</span>
                    </Link>

                    {/* Main content */}
                    <div className="mt-12 xl:mt-14 max-w-xl">

                        <div className="inline-flex items-center gap-2 rounded-full border border-violet-300/20 bg-violet-300/10 px-4 py-2 text-xs font-semibold tracking-wide text-violet-200">
                            <Sparkles size={14} />
                            INTELLIGENT VISUAL DISCOVERY
                        </div>

                        <h1 className="mt-6 text-5xl xl:text-6xl font-bold tracking-tight leading-[1.12]">
                            See it.
                            <br />
                            <span className="text-transparent bg-clip-text bg-gradient-to-r from-violet-300 via-indigo-300 to-sky-300">
                                Find it.
                            </span>
                        </h1>

                        <p className="mt-5 max-w-md text-base xl:text-lg leading-relaxed text-slate-400">
                            Your inspiration deserves more than a keyword.
                            Discover products through the power of visual AI.
                        </p>

                        {/* Visual showcase */}
                        <div className="mt-8 max-w-[510px] rounded-3xl border border-white/10 bg-white/[0.06] backdrop-blur-xl p-4 shadow-2xl">

                            <div className="flex justify-between items-center px-2 pb-3">
                                <div>
                                    <p className="font-semibold text-sm">Explore by inspiration</p>
                                    <p className="text-xs text-slate-400 mt-1">
                                        A smarter way to discover
                                    </p>
                                </div>

                                <div className="w-10 h-10 rounded-xl bg-violet-500/15 text-violet-200 flex items-center justify-center">
                                    <Search size={19} />
                                </div>
                            </div>

                            <div className="grid grid-cols-5 gap-3">
                                <div className="col-span-3 h-48 rounded-2xl overflow-hidden vf-auth-visual">
                                    <img
                                        src="https://images.unsplash.com/photo-1490481651871-ab68de25d43d?w=800"
                                        alt="Fashion collection"
                                        className="w-full h-full object-cover"
                                    />
                                </div>

                                <div className="col-span-2 flex flex-col gap-3">
                                    <div className="h-[90px] rounded-2xl overflow-hidden vf-auth-visual">
                                        <img
                                            src="https://images.unsplash.com/photo-1548036328-c9fa89d128fa?w=500"
                                            alt="Fashion handbag"
                                            className="w-full h-full object-cover"
                                        />
                                    </div>

                                    <div className="h-[90px] rounded-2xl overflow-hidden vf-auth-visual">
                                        <img
                                            src="https://images.unsplash.com/photo-1542291026-7eec264c27ff?w=500"
                                            alt="Sneakers"
                                            className="w-full h-full object-cover"
                                        />
                                    </div>
                                </div>
                            </div>

                            <div className="flex items-center justify-between px-2 pt-3">
                                <span className="text-xs text-slate-400">
                                    Discover products that match your style
                                </span>
                                <span className="flex items-center gap-1 text-xs text-violet-300">
                                    <Zap size={13} /> AI powered
                                </span>
                            </div>
                        </div>
                    </div>
                </div>

                {/* Footer: additional top breathing space */}
                <div className="relative z-10 flex items-center justify-between text-xs text-slate-500 pt-8 mt-8">
                    <span>© 2026 VisualFind</span>
                    <span>Discover beyond the ordinary.</span>
                </div>
            </section>

            {/* Right login section */}
            <section className="relative flex-1 flex items-center justify-center px-5 py-12 sm:px-10 lg:px-12 xl:px-20 overflow-hidden">

                <div className="absolute -top-32 -right-32 w-80 h-80 bg-violet-200/30 rounded-full blur-[100px] pointer-events-none" />
                <div className="absolute -bottom-32 -left-32 w-80 h-80 bg-indigo-200/30 rounded-full blur-[100px] pointer-events-none" />

                <div className="relative z-10 w-full max-w-[430px] vf-auth-card">

                    <Link to="/login" className="lg:hidden flex items-center gap-3 mb-14">
                        <div className="w-11 h-11 rounded-xl bg-gradient-to-br from-violet-600 to-indigo-600 text-white flex items-center justify-center shadow-lg shadow-violet-200">
                            <ScanSearch size={23} />
                        </div>
                        <span className="text-xl font-extrabold text-slate-900">VisualFind</span>
                    </Link>

                    <div className="mb-9">
                        <div className="flex items-center gap-2 text-indigo-600 text-xs font-bold tracking-[0.18em] uppercase mb-4">
                            <span className="w-7 h-px bg-indigo-500" />
                            Welcome back
                        </div>

                        <h2 className="text-4xl sm:text-[44px] font-bold tracking-tight text-slate-900">
                            Sign in<span className="text-indigo-600">.</span>
                        </h2>

                        <p className="text-slate-500 text-sm mt-3 leading-relaxed">
                            Pick up where your visual discovery journey left off.
                        </p>
                    </div>

                    <form onSubmit={handleSubmit} className="space-y-5">

                        <div>
                            <label htmlFor="login-email" className="block text-sm font-semibold text-slate-700 mb-2">
                                Email address
                            </label>

                            <input
                                id="login-email"
                                type="email"
                                name="email"
                                value={formData.email}
                                onChange={handleChange}
                                placeholder="you@example.com"
                                autoComplete="email"
                                required
                                className="w-full h-14 px-4 rounded-xl border border-slate-200 bg-white/90 text-slate-900 text-sm placeholder:text-slate-400 focus:border-indigo-500 focus:ring-4 focus:ring-indigo-500/10"
                            />
                        </div>

                        <div>
                            <div className="flex justify-between items-center mb-2">
                                <label htmlFor="login-password" className="text-sm font-semibold text-slate-700">
                                    Password
                                </label>

                                <Link to="/forgot-password" className="text-xs font-semibold text-indigo-600 hover:text-indigo-800">
                                    Forgot password?
                                </Link>
                            </div>

                            <div className="relative">
                                <input
                                    id="login-password"
                                    type={showPassword ? "text" : "password"}
                                    name="password"
                                    value={formData.password}
                                    onChange={handleChange}
                                    placeholder="Enter your password"
                                    autoComplete="current-password"
                                    required
                                    className="w-full h-14 px-4 pr-12 rounded-xl border border-slate-200 bg-white/90 text-slate-900 text-sm placeholder:text-slate-400 focus:border-indigo-500 focus:ring-4 focus:ring-indigo-500/10"
                                />

                                <button
                                    type="button"
                                    onClick={() => setShowPassword(!showPassword)}
                                    aria-label={showPassword ? "Hide password" : "Show password"}
                                    className="absolute right-4 top-1/2 -translate-y-1/2 text-slate-400 hover:text-indigo-600"
                                >
                                    {showPassword ? <EyeOff size={19} /> : <Eye size={19} />}
                                </button>
                            </div>
                        </div>

                        <button
                            type="submit"
                            disabled={loading}
                            className="group w-full h-14 mt-2 rounded-xl bg-gradient-to-r from-indigo-600 via-violet-600 to-indigo-600 bg-[length:200%_100%] hover:bg-right text-white font-semibold text-sm flex items-center justify-center gap-3 shadow-lg shadow-indigo-200 hover:shadow-xl hover:shadow-indigo-200/80 hover:-translate-y-0.5 disabled:opacity-60 disabled:cursor-not-allowed"
                        >
                            {loading ? (
                                <>
                                    <LoaderCircle size={19} className="animate-spin" />
                                    Signing in...
                                </>
                            ) : (
                                <>
                                    Sign in to your account
                                    <ArrowRight size={18} className="group-hover:translate-x-1 transition-transform" />
                                </>
                            )}
                        </button>
                    </form>

                    <div className="relative my-8">
                        <div className="absolute inset-0 flex items-center">
                            <div className="w-full border-t border-slate-200" />
                        </div>

                        <div className="relative flex justify-center">
                            <span className="bg-[#f8f9ff] px-4 text-xs text-slate-400">
                                NEW TO VISUALFIND?
                            </span>
                        </div>
                    </div>

                    <div className="text-center text-sm text-slate-500">
                        Don't have an account?{" "}
                        <Link to="/register" className="font-bold text-indigo-600 hover:text-indigo-800">
                            Create an account <ArrowRight size={14} className="inline" />
                        </Link>
                    </div>

                    <div className="mt-10 flex items-center justify-center gap-2 text-xs text-slate-400">
                        <ShieldCheck size={16} className="text-emerald-500" />
                        Your account information is securely protected.
                    </div>

                    <div className="mt-8 text-center text-[11px] text-slate-400 lg:hidden">
                        © 2026 VisualFind · AI Product Discovery
                    </div>
                </div>
            </section>
        </div>
    );
}

export default Login;
