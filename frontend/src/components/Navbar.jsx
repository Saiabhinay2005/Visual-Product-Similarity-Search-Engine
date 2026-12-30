
import { useEffect, useRef, useState } from "react";
import {
    ScanSearch,
    UserCircle,
    Menu,
    LogOut,
    ChevronDown,
    Settings,
    UserRound,
    Sparkles,
    X,
} from "lucide-react";

import { useNavigate } from "react-router-dom";
import { useAuth } from "../context/AuthContext";

function Navbar({ onMenuClick }) {
    const { user, logout } = useAuth();
    const navigate = useNavigate();

    const [profileOpen, setProfileOpen] = useState(false);
    const [loggingOut, setLoggingOut] = useState(false);
    const dropdownRef = useRef(null);

    useEffect(() => {
        const handleOutsideClick = (event) => {
            if (
                dropdownRef.current &&
                !dropdownRef.current.contains(event.target)
            ) {
                setProfileOpen(false);
            }
        };

        const handleEscape = (event) => {
            if (event.key === "Escape") {
                setProfileOpen(false);
            }
        };

        document.addEventListener("mousedown", handleOutsideClick);
        document.addEventListener("keydown", handleEscape);

        return () => {
            document.removeEventListener("mousedown", handleOutsideClick);
            document.removeEventListener("keydown", handleEscape);
        };
    }, []);

    const handleLogout = async () => {
        setLoggingOut(true);

        try {
            await logout();
            navigate("/login", { replace: true });
        } catch (error) {
            console.error("Logout failed:", error);
        } finally {
            setLoggingOut(false);
            setProfileOpen(false);
        }
    };

    const initials = (user?.full_name || "User")
        .trim()
        .split(/\s+/)
        .slice(0, 2)
        .map((part) => part[0]?.toUpperCase())
        .join("");

    return (
        <header className="sticky top-0 h-20 bg-white/90 border-b border-slate-200/80 flex items-center justify-between px-4 sm:px-6 lg:px-8 relative z-50">

            {/* Brand */}
            <div className="flex items-center gap-3">
                <button
                    type="button"
                    onClick={onMenuClick}
                    aria-label="Open navigation menu"
                    className="lg:hidden w-10 h-10 flex items-center justify-center rounded-xl text-slate-600 hover:text-indigo-600 hover:bg-indigo-50"
                >
                    <Menu size={22} />
                </button>

                <button
                    type="button"
                    onClick={() => navigate("/")}
                    className="flex items-center gap-3 text-left"
                >
                    <div className="w-11 h-11 rounded-2xl bg-gradient-to-br from-indigo-600 to-violet-500 text-white flex items-center justify-center shadow-lg shadow-indigo-200">
                        <ScanSearch size={23} strokeWidth={2.2} />
                    </div>

                    <div>
                        <h1 className="text-lg font-extrabold tracking-tight text-slate-900">
                            VisualFind
                        </h1>
                        <div className="flex items-center gap-1.5">
                            <Sparkles size={11} className="text-indigo-500" />
                            <p className="text-[11px] font-medium tracking-wide text-slate-500">
                                AI PRODUCT DISCOVERY
                            </p>
                        </div>
                    </div>
                </button>
            </div>

            {/* Profile */}
            <div className="relative" ref={dropdownRef}>
                <button
                    type="button"
                    onClick={() => setProfileOpen((current) => !current)}
                    aria-expanded={profileOpen}
                    aria-label="Open profile menu"
                    className="flex items-center gap-2 sm:gap-3 rounded-2xl px-2 sm:px-3 py-2 hover:bg-slate-50 border border-transparent hover:border-slate-200"
                >
                    <div className="w-10 h-10 rounded-full bg-gradient-to-br from-indigo-500 to-violet-500 text-white flex items-center justify-center text-sm font-bold shadow-md shadow-indigo-100">
                        {initials || <UserCircle size={23} />}
                    </div>

                    <div className="hidden sm:block text-left">
                        <p className="text-sm font-semibold text-slate-800 max-w-36 truncate">
                            {user?.full_name || "User"}
                        </p>
                        <p className="text-xs text-slate-500">
                            Welcome back
                        </p>
                    </div>

                    <ChevronDown
                        size={16}
                        className={`hidden sm:block text-slate-400 transition-transform duration-200 ${profileOpen ? "rotate-180" : ""
                            }`}
                    />
                </button>

                {profileOpen && (
                    <div className="vf-dropdown absolute right-0 top-full mt-3 w-[min(17rem,calc(100vw-2rem))] bg-white border border-slate-200 rounded-2xl overflow-hidden">
                        <div className="p-4 bg-gradient-to-br from-indigo-50 to-violet-50 border-b border-indigo-100">
                            <div className="flex items-center gap-3">
                                <div className="w-11 h-11 rounded-full bg-gradient-to-br from-indigo-500 to-violet-500 text-white flex items-center justify-center font-bold">
                                    {initials}
                                </div>

                                <div className="min-w-0">
                                    <p className="text-sm font-bold text-slate-900 truncate">
                                        {user?.full_name || "User"}
                                    </p>
                                    <p className="text-xs text-slate-500 truncate mt-0.5">
                                        {user?.email || "Your account"}
                                    </p>
                                </div>
                            </div>
                        </div>

                        <div className="p-2">
                            <button
                                type="button"
                                onClick={() => setProfileOpen(false)}
                                className="w-full flex items-center gap-3 px-3 py-3 text-sm text-slate-600 hover:bg-indigo-50 hover:text-indigo-700 rounded-xl"
                            >
                                <UserRound size={17} />
                                My Profile
                            </button>

                            <button
                                type="button"
                                onClick={() => setProfileOpen(false)}
                                className="w-full flex items-center gap-3 px-3 py-3 text-sm text-slate-600 hover:bg-indigo-50 hover:text-indigo-700 rounded-xl"
                            >
                                <Settings size={17} />
                                Settings
                            </button>

                            <div className="border-t border-slate-100 my-2" />

                            <button
                                type="button"
                                onClick={handleLogout}
                                disabled={loggingOut}
                                className="w-full flex items-center gap-3 px-3 py-3 text-sm font-semibold text-rose-600 hover:bg-rose-50 rounded-xl"
                            >
                                <LogOut size={17} />
                                {loggingOut ? "Logging out..." : "Log out"}
                            </button>
                        </div>
                    </div>
                )}
            </div>
        </header>
    );
}

export default Navbar;
