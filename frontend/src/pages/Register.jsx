
import { useState, useEffect } from "react";
import { Link, useNavigate } from "react-router-dom";
import {
    Eye, EyeOff, ScanSearch, ArrowRight, Check,
    Sparkles, LoaderCircle, AlertCircle, X,
    ShieldCheck, Search, UserRound, Mail, LockKeyhole
} from "lucide-react";

import api from "../api/axios";

function Register() {
    const navigate = useNavigate();

    const [formData, setFormData] = useState({
        full_name: "",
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

    const passwordStrength = (() => {
        const password = formData.password;
        let score = 0;
        if (password.length >= 8) score++;
        if (/[A-Z]/.test(password)) score++;
        if (/[0-9]/.test(password)) score++;
        if (/[^A-Za-z0-9]/.test(password)) score++;
        return score;
    })();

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

        if (formData.full_name.trim().length < 2) {
            showNotification("error", "Please enter your full name.");
            return;
        }

        if (formData.password.length < 8) {
            showNotification("error", "Password must contain at least 8 characters.");
            return;
        }

        try {
            setLoading(true);

            await api.post("/api/auth/register", {
                full_name: formData.full_name.trim(),
                email: formData.email.trim(),
                password: formData.password,
            });

            showNotification("success", "Account created successfully! Redirecting...");
            setTimeout(() => navigate("/login"), 1500);
        } catch (err) {
            const detail = err.response?.data?.detail;
            showNotification(
                "error",
                typeof detail === "string"
                    ? detail
                    : "Registration failed. Please try again."
            );
        } finally {
            setLoading(false);
        }
    };

    const strengthLabels = ["Too short", "Weak", "Fair", "Good", "Strong"];
    const strengthColors = [
        "bg-slate-200",
        "bg-red-400",
        "bg-orange-400",
        "bg-amber-400",
        "bg-emerald-500",
    ];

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
                                {toast.type === "success" ? "Success" : "Registration failed"}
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
                    <Link to="/register" className="inline-flex items-center gap-3 group">
                        <div className="w-12 h-12 rounded-2xl bg-gradient-to-br from-violet-500 to-indigo-600 flex items-center justify-center shadow-lg shadow-indigo-950/40 group-hover:rotate-6 transition duration-300">
                            <ScanSearch size={25} />
                        </div>
                        <span className="text-2xl font-extrabold tracking-tight">VisualFind</span>
                    </Link>

                    {/* Main content */}
                    <div className="mt-12 xl:mt-14 max-w-xl">

                        <div className="inline-flex items-center gap-2 rounded-full border border-violet-300/20 bg-violet-300/10 px-4 py-2 text-xs font-semibold tracking-wide text-violet-200">
                            <Sparkles size={14} />
                            YOUR DISCOVERY STARTS HERE
                        </div>

                        <h1 className="mt-6 text-5xl xl:text-6xl font-bold tracking-tight leading-[1.12]">
                            Discover more.
                            <br />
                            <span className="text-transparent bg-clip-text bg-gradient-to-r from-violet-300 via-indigo-300 to-sky-300">
                                Search visually.
                            </span>
                        </h1>

                        <p className="mt-5 max-w-md text-base xl:text-lg leading-relaxed text-slate-400">
                            Turn inspiration into discovery. Find visually similar
                            products using the power of artificial intelligence.
                        </p>

                        {/* Visual showcase */}
                        <div className="relative mt-8 max-w-[510px]">
                            <div className="absolute inset-0 bg-violet-600/10 blur-3xl" />

                            <div className="relative rounded-3xl border border-white/10 bg-white/[0.06] backdrop-blur-xl p-4 shadow-2xl">

                                <div className="flex justify-between items-center px-2 pb-3">
                                    <div>
                                        <p className="font-semibold text-sm">Visual inspiration</p>
                                        <p className="text-xs text-slate-400 mt-1">
                                            Explore products in a new way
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
                                                alt="Fashion sneakers"
                                                className="w-full h-full object-cover"
                                            />
                                        </div>
                                    </div>
                                </div>

                                <div className="flex items-center justify-between px-2 pt-3">
                                    <span className="text-xs text-slate-400">
                                        Find products that inspire you
                                    </span>
                                    <span className="flex items-center gap-1 text-xs text-violet-300">
                                        <Sparkles size={13} /> AI powered
                                    </span>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>

                {/* Footer */}
                <div className="relative z-10 flex items-center justify-between text-xs text-slate-500 pt-8 mt-8">
                    <span>© 2026 VisualFind</span>
                    <span>Discover beyond the ordinary.</span>
                </div>
            </section>

            {/* Right registration section */}
            <section className="relative flex-1 flex items-center justify-center px-5 py-10 sm:px-10 lg:px-12 xl:px-20 overflow-hidden">

                <div className="absolute -top-32 -right-32 w-80 h-80 bg-violet-200/30 rounded-full blur-[100px] pointer-events-none" />
                <div className="absolute -bottom-32 -left-32 w-80 h-80 bg-indigo-200/30 rounded-full blur-[100px] pointer-events-none" />

                <div className="relative z-10 w-full max-w-[440px] vf-auth-card">

                    <Link to="/register" className="lg:hidden flex items-center gap-3 mb-10">
                        <div className="w-11 h-11 rounded-xl bg-gradient-to-br from-violet-600 to-indigo-600 text-white flex items-center justify-center shadow-lg shadow-violet-200">
                            <ScanSearch size={23} />
                        </div>
                        <span className="text-xl font-extrabold text-slate-900">VisualFind</span>
                    </Link>

                    <div className="mb-8">
                        <div className="flex items-center gap-2 text-indigo-600 text-xs font-bold tracking-[0.18em] uppercase mb-4">
                            <span className="w-7 h-px bg-indigo-500" />
                            Get started for free
                        </div>

                        <h2 className="text-4xl sm:text-[42px] font-bold tracking-tight text-slate-900">
                            Create account<span className="text-indigo-600">.</span>
                        </h2>

                        <p className="text-slate-500 text-sm mt-3 leading-relaxed">
                            Join VisualFind and discover products in a whole new way.
                        </p>
                    </div>

                    <form onSubmit={handleSubmit} className="space-y-5">

                        <div>
                            <label htmlFor="register-name" className="block text-sm font-semibold text-slate-700 mb-2">
                                Full name
                            </label>

                            <div className="relative">
                                <UserRound size={18} className="absolute left-4 top-1/2 -translate-y-1/2 text-slate-400" />

                                <input
                                    id="register-name"
                                    type="text"
                                    name="full_name"
                                    value={formData.full_name}
                                    onChange={handleChange}
                                    placeholder="Enter your full name"
                                    autoComplete="name"
                                    required
                                    minLength={2}
                                    maxLength={100}
                                    className="w-full h-[52px] pl-11 pr-4 rounded-xl border border-slate-200 bg-white/90 text-slate-900 text-sm placeholder:text-slate-400 focus:border-indigo-500 focus:ring-4 focus:ring-indigo-500/10"
                                />
                            </div>
                        </div>

                        <div>
                            <label htmlFor="register-email" className="block text-sm font-semibold text-slate-700 mb-2">
                                Email address
                            </label>

                            <div className="relative">
                                <Mail size={18} className="absolute left-4 top-1/2 -translate-y-1/2 text-slate-400" />

                                <input
                                    id="register-email"
                                    type="email"
                                    name="email"
                                    value={formData.email}
                                    onChange={handleChange}
                                    placeholder="you@example.com"
                                    autoComplete="email"
                                    required
                                    className="w-full h-[52px] pl-11 pr-4 rounded-xl border border-slate-200 bg-white/90 text-slate-900 text-sm placeholder:text-slate-400 focus:border-indigo-500 focus:ring-4 focus:ring-indigo-500/10"
                                />
                            </div>
                        </div>

                        <div>
                            <div className="flex justify-between items-center mb-2">
                                <label htmlFor="register-password" className="text-sm font-semibold text-slate-700">
                                    Password
                                </label>
                                <span className="text-xs text-slate-400">At least 8 characters</span>
                            </div>

                            <div className="relative">
                                <LockKeyhole size={18} className="absolute left-4 top-1/2 -translate-y-1/2 text-slate-400" />

                                <input
                                    id="register-password"
                                    type={showPassword ? "text" : "password"}
                                    name="password"
                                    value={formData.password}
                                    onChange={handleChange}
                                    placeholder="Create a strong password"
                                    autoComplete="new-password"
                                    minLength={8}
                                    maxLength={128}
                                    required
                                    className="w-full h-[52px] pl-11 pr-12 rounded-xl border border-slate-200 bg-white/90 text-slate-900 text-sm placeholder:text-slate-400 focus:border-indigo-500 focus:ring-4 focus:ring-indigo-500/10"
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

                            {formData.password && (
                                <div className="mt-3">
                                    <div className="flex gap-1.5">
                                        {[1, 2, 3, 4].map((level) => (
                                            <div
                                                key={level}
                                                className={`h-1.5 flex-1 rounded-full transition-all duration-300 ${passwordStrength >= level
                                                    ? strengthColors[passwordStrength]
                                                    : "bg-slate-200"
                                                    }`}
                                            />
                                        ))}
                                    </div>

                                    <p className="text-xs text-slate-500 mt-2">
                                        Password strength:{" "}
                                        <span className="font-semibold text-slate-700">
                                            {strengthLabels[passwordStrength]}
                                        </span>
                                    </p>
                                </div>
                            )}
                        </div>

                        <button
                            type="submit"
                            disabled={loading}
                            className="group w-full h-14 mt-2 rounded-xl bg-gradient-to-r from-indigo-600 via-violet-600 to-indigo-600 bg-[length:200%_100%] hover:bg-right text-white font-semibold text-sm flex items-center justify-center gap-3 shadow-lg shadow-indigo-200 hover:shadow-xl hover:shadow-indigo-200/80 hover:-translate-y-0.5 disabled:opacity-60 disabled:cursor-not-allowed"
                        >
                            {loading ? (
                                <>
                                    <LoaderCircle size={19} className="animate-spin" />
                                    Creating account...
                                </>
                            ) : (
                                <>
                                    Create your account
                                    <ArrowRight size={18} className="group-hover:translate-x-1 transition-transform" />
                                </>
                            )}
                        </button>
                    </form>

                    <div className="relative my-7">
                        <div className="absolute inset-0 flex items-center">
                            <div className="w-full border-t border-slate-200" />
                        </div>

                        <div className="relative flex justify-center">
                            <span className="bg-[#f8f9ff] px-4 text-xs text-slate-400">
                                ALREADY A MEMBER?
                            </span>
                        </div>
                    </div>

                    <div className="text-center text-sm text-slate-500">
                        Already have an account?{" "}
                        <Link to="/login" className="font-bold text-indigo-600 hover:text-indigo-800">
                            Sign in <ArrowRight size={14} className="inline" />
                        </Link>
                    </div>

                    <div className="mt-9 flex items-center justify-center gap-2 text-xs text-slate-400">
                        <ShieldCheck size={16} className="text-emerald-500" />
                        Your account information is securely protected.
                    </div>

                    <div className="mt-7 text-center text-[11px] text-slate-400 lg:hidden">
                        © 2026 VisualFind · AI Product Discovery
                    </div>
                </div>
            </section>
        </div>
    );
}

export default Register;
