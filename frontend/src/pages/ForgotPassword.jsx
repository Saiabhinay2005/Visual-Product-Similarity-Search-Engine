import { useState } from "react";
import { Link } from "react-router-dom";
import { ScanSearch, Mail, ArrowLeft, CheckCircle } from "lucide-react";
import api from "../api/axios";

function ForgotPassword() {
    const [email, setEmail] = useState("");
    const [loading, setLoading] = useState(false);
    const [submitted, setSubmitted] = useState(false);
    const [error, setError] = useState("");

    const handleSubmit = async (e) => {
        e.preventDefault();

        setLoading(true);
        setError("");

        try {
            await api.post("/api/auth/forgot-password", {
                email: email.trim()
            });

            setSubmitted(true);

        } catch (err) {
            setError(
                err.response?.data?.detail ||
                "Unable to process your request. Please try again."
            );
        } finally {
            setLoading(false);
        }
    };

    return (
        <div className="min-h-screen bg-[#f8f9fc] flex items-center justify-center px-4 py-10">

            <div className="w-full max-w-md">

                {/* Brand */}
                <Link to="/login" className="flex items-center justify-center gap-3 mb-10">
                    <div className="w-11 h-11 rounded-xl bg-indigo-600 flex items-center justify-center text-white">
                        <ScanSearch size={24} />
                    </div>

                    <span className="text-xl font-bold text-slate-900">
                        VisualFind
                    </span>
                </Link>

                <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-8">

                    {!submitted ? (
                        <>
                            {/* Heading */}
                            <div className="text-center mb-8">

                                <div className="w-16 h-16 mx-auto rounded-2xl bg-indigo-50 flex items-center justify-center text-indigo-600 mb-5">
                                    <Mail size={30} />
                                </div>

                                <h1 className="text-2xl font-bold text-slate-900">
                                    Forgot Password?
                                </h1>

                                <p className="text-sm text-slate-500 mt-2 leading-6">
                                    No worries! Enter your registered email address
                                    and we'll send you a link to reset your password.
                                </p>

                            </div>

                            {/* Form */}
                            <form onSubmit={handleSubmit} className="space-y-5">

                                <div>
                                    <label className="block text-sm font-medium text-slate-700 mb-2">
                                        Email Address
                                    </label>

                                    <input
                                        type="email"
                                        value={email}
                                        onChange={(e) => setEmail(e.target.value)}
                                        placeholder="Enter your email address"
                                        required
                                        className="w-full h-12 px-4 border border-slate-200 rounded-xl outline-none focus:border-indigo-500 focus:ring-2 focus:ring-indigo-100 transition"
                                    />
                                </div>

                                {error && (
                                    <div className="bg-red-50 text-red-600 text-sm p-3 rounded-lg">
                                        {error}
                                    </div>
                                )}

                                <button
                                    type="submit"
                                    disabled={loading}
                                    className="w-full h-12 bg-indigo-600 hover:bg-indigo-700 disabled:opacity-60 text-white font-semibold rounded-xl transition"
                                >
                                    {loading ? "Sending..." : "Send Reset Link"}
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

                        /* Success message */
                        <div className="text-center py-5">

                            <div className="w-16 h-16 mx-auto rounded-full bg-green-50 text-green-600 flex items-center justify-center mb-5">
                                <CheckCircle size={32} />
                            </div>

                            <h1 className="text-2xl font-bold text-slate-900">
                                Check Your Email
                            </h1>

                            <p className="text-sm text-slate-500 mt-3 leading-6">
                                If an account exists for this email,
                                a password reset link will be sent.
                                Please check your inbox and spam folder.
                            </p>

                            <button
                                onClick={() => {
                                    setSubmitted(false);
                                    setEmail("");
                                }}
                                className="mt-7 text-sm font-semibold text-indigo-600 hover:text-indigo-700"
                            >
                                Try another email
                            </button>

                            <Link
                                to="/login"
                                className="flex items-center justify-center gap-2 text-sm text-slate-500 hover:text-indigo-600 mt-6"
                            >
                                <ArrowLeft size={16} />
                                Back to Login
                            </Link>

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

export default ForgotPassword;
