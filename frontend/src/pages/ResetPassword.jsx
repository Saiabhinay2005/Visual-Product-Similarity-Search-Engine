
import { useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import {
    ScanSearch,
    LockKeyhole,
    Eye,
    EyeOff,
    CheckCircle,
    ArrowLeft,
} from "lucide-react";

import api from "../api/axios";

function ResetPassword() {
    const [searchParams] = useSearchParams();
    const navigate = useNavigate();

    const token = searchParams.get("token");

    const [password, setPassword] = useState("");
    const [confirmPassword, setConfirmPassword] = useState("");
    const [showPassword, setShowPassword] = useState(false);
    const [showConfirmPassword, setShowConfirmPassword] = useState(false);

    const [loading, setLoading] = useState(false);
    const [success, setSuccess] = useState(false);
    const [error, setError] = useState("");

    const handleSubmit = async (e) => {
        e.preventDefault();
        setError("");

        if (!token) {
            setError("Invalid or missing reset token. Please request a new link.");
            return;
        }

        if (password !== confirmPassword) {
            setError("Passwords do not match.");
            return;
        }

        if (password.length < 8) {
            setError("Password must contain at least 8 characters.");
            return;
        }

        setLoading(true);

        try {
            await api.post("/api/auth/reset-password", {
                token: token,
                new_password: password,
                confirm_password: confirmPassword,
            });

            setSuccess(true);
        } catch (err) {
            const detail = err.response?.data?.detail;

            setError(
                typeof detail === "string"
                    ? detail
                    : "Unable to reset password. Your link may have expired."
            );
        } finally {
            setLoading(false);
        }
    };

    return (
        <div className="min-h-screen bg-[#f8f9fc] flex items-center justify-center px-4 py-10">
            <div className="w-full max-w-md">

                <Link
                    to="/login"
                    className="flex items-center justify-center gap-3 mb-10"
                >
                    <div className="w-11 h-11 rounded-xl bg-indigo-600 flex items-center justify-center text-white">
                        <ScanSearch size={24} />
                    </div>
                    <span className="text-xl font-bold text-slate-900">
                        VisualFind
                    </span>
                </Link>

                <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-8">

                    {!success ? (
                        <>
                            {!token && (
                                <div className="bg-red-50 border border-red-100 rounded-xl p-4 mb-5">
                                    <p className="text-sm font-semibold text-red-700">
                                        Invalid Reset Link
                                    </p>
                                    <p className="text-sm text-red-600 mt-1">
                                        This link is missing its reset token. Please request a new one.
                                    </p>
                                    <Link
                                        to="/forgot-password"
                                        className="inline-block mt-3 text-sm font-semibold text-indigo-600 hover:text-indigo-700"
                                    >
                                        Request a new reset link
                                    </Link>
                                </div>
                            )}
                            <div className="text-center mb-8">
                                <div className="w-16 h-16 mx-auto rounded-2xl bg-indigo-50 flex items-center justify-center text-indigo-600 mb-5">
                                    <LockKeyhole size={30} />
                                </div>

                                <h1 className="text-2xl font-bold text-slate-900">
                                    Reset Your Password
                                </h1>

                                <p className="text-sm text-slate-500 mt-2 leading-6">
                                    Create a new password for your VisualFind account.
                                </p>
                            </div>

                            <form onSubmit={handleSubmit} className="space-y-5">

                                <div>
                                    <label className="block text-sm font-medium text-slate-700 mb-2">
                                        New Password
                                    </label>

                                    <div className="relative">
                                        <input
                                            type={showPassword ? "text" : "password"}
                                            value={password}
                                            onChange={(e) => setPassword(e.target.value)}
                                            placeholder="Enter new password"
                                            minLength={8}
                                            maxLength={128}
                                            required
                                            className="w-full h-12 px-4 pr-12 border border-slate-200 rounded-xl outline-none focus:border-indigo-500 focus:ring-2 focus:ring-indigo-100 transition"
                                        />

                                        <button
                                            type="button"
                                            onClick={() => setShowPassword(!showPassword)}
                                            className="absolute right-4 top-1/2 -translate-y-1/2 text-slate-400 hover:text-slate-700"
                                        >
                                            {showPassword ? <EyeOff size={18} /> : <Eye size={18} />}
                                        </button>
                                    </div>
                                </div>

                                <div>
                                    <label className="block text-sm font-medium text-slate-700 mb-2">
                                        Confirm Password
                                    </label>

                                    <div className="relative">
                                        <input
                                            type={showConfirmPassword ? "text" : "password"}
                                            value={confirmPassword}
                                            onChange={(e) => setConfirmPassword(e.target.value)}
                                            placeholder="Confirm new password"
                                            minLength={8}
                                            maxLength={128}
                                            required
                                            className="w-full h-12 px-4 pr-12 border border-slate-200 rounded-xl outline-none focus:border-indigo-500 focus:ring-2 focus:ring-indigo-100 transition"
                                        />

                                        <button
                                            type="button"
                                            onClick={() => setShowConfirmPassword(!showConfirmPassword)}
                                            className="absolute right-4 top-1/2 -translate-y-1/2 text-slate-400 hover:text-slate-700"
                                        >
                                            {showConfirmPassword ? <EyeOff size={18} /> : <Eye size={18} />}
                                        </button>
                                    </div>
                                </div>

                                {error && (
                                    <div className="bg-red-50 border border-red-100 text-red-600 text-sm p-3 rounded-lg">
                                        <p>{error}</p>

                                        <Link
                                            to="/forgot-password"
                                            className="inline-block mt-2 font-semibold text-indigo-600 hover:text-indigo-700"
                                        >
                                            Request a new reset link
                                        </Link>
                                    </div>
                                )}

                                <button
                                    type="submit"
                                    disabled={loading || !token}
                                    className="w-full h-12 bg-indigo-600 hover:bg-indigo-700 disabled:opacity-60 text-white font-semibold rounded-xl transition"
                                >
                                    {loading ? "Resetting Password..." : "Reset Password"}
                                </button>
                            </form>

                            <Link
                                to="/login"
                                className="flex items-center justify-center gap-2 text-sm text-slate-500 hover:text-indigo-600 mt-7 transition"
                            >
                                <ArrowLeft size={16} />
                                Back to Login
                            </Link>
                        </>
                    ) : (
                        <div className="text-center py-5">
                            <div className="w-16 h-16 mx-auto rounded-full bg-green-50 text-green-600 flex items-center justify-center mb-5">
                                <CheckCircle size={32} />
                            </div>

                            <h1 className="text-2xl font-bold text-slate-900">
                                Password Reset Successful!
                            </h1>

                            <p className="text-sm text-slate-500 mt-3 leading-6">
                                Your password has been updated successfully.
                                You can now log in using your new password.
                            </p>

                            <button
                                onClick={() => navigate("/login")}
                                className="w-full h-12 mt-7 bg-indigo-600 hover:bg-indigo-700 text-white font-semibold rounded-xl transition"
                            >
                                Go to Login
                            </button>
                        </div>
                    )}
                </div>

                <p className="text-center text-xs text-slate-400 mt-7">
                    © 2026 VisualFind. AI Product Discovery.
                </p>
            </div>
        </div>
    );
}

export default ResetPassword;
