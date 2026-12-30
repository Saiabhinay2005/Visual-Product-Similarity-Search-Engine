
import { useState } from "react";
import {
    LayoutDashboard,
    ScanSearch,
    Heart,
    ChartNoAxesCombined,
    Settings,
    HelpCircle,
    X,
    Sparkles,
    ChevronRight,
} from "lucide-react";

function Sidebar({ mobileOpen = false, onClose = () => { } }) {
    const [activeItem, setActiveItem] = useState("Dashboard");

    const menuItems = [
        { name: "Dashboard", icon: LayoutDashboard },
        { name: "Visual Search", icon: ScanSearch },
        { name: "Collections", icon: Heart },
        { name: "Analytics", icon: ChartNoAxesCombined },
    ];

    const sidebarContent = (
        <>
            <div>
                <div className="flex items-center justify-between px-3 mb-5">
                    <p className="text-[11px] font-bold uppercase tracking-[0.16em] text-slate-400">
                        Workspace
                    </p>

                    <span className="text-[10px] font-semibold text-indigo-500 bg-indigo-50 px-2 py-1 rounded-full">
                        PERSONAL
                    </span>
                </div>

                <nav className="space-y-1.5">
                    {menuItems.map((item) => {
                        const Icon = item.icon;
                        const isActive = activeItem === item.name;

                        return (
                            <button
                                key={item.name}
                                type="button"
                                onClick={() => {
                                    setActiveItem(item.name);
                                    onClose();
                                }}
                                className={`vf-sidebar-item ${isActive ? "is-active" : ""
                                    } w-full flex items-center justify-between px-3 py-3.5 rounded-xl text-sm font-semibold ${isActive
                                        ? "bg-indigo-50 text-indigo-700"
                                        : "text-slate-500 hover:text-slate-900 hover:bg-slate-50"
                                    }`}
                            >
                                <span className="relative z-10 flex items-center gap-3">
                                    <Icon
                                        size={19}
                                        strokeWidth={isActive ? 2.3 : 1.9}
                                    />
                                    {item.name}
                                </span>

                                {isActive && (
                                    <ChevronRight
                                        size={16}
                                        className="relative z-10 text-indigo-500"
                                    />
                                )}
                            </button>
                        );
                    })}
                </nav>
            </div>

            <div className="space-y-3">
                <div className="rounded-2xl bg-gradient-to-br from-indigo-600 to-violet-600 p-4 text-white relative overflow-hidden">
                    <div className="absolute -right-5 -top-5 w-24 h-24 rounded-full bg-white/10" />
                    <div className="absolute right-5 bottom-4 w-12 h-12 rounded-full bg-white/10" />

                    <div className="relative z-10">
                        <div className="w-9 h-9 rounded-xl bg-white/15 flex items-center justify-center mb-3">
                            <Sparkles size={18} />
                        </div>

                        <p className="text-sm font-bold">
                            Discover visually.
                        </p>

                        <p className="text-xs text-indigo-100 leading-relaxed mt-1">
                            Find products that match your style with AI.
                        </p>
                    </div>
                </div>

                <button
                    type="button"
                    onClick={onClose}
                    className="w-full flex items-center gap-3 px-3 py-3 text-sm font-medium text-slate-500 hover:bg-slate-50 hover:text-slate-800 rounded-xl"
                >
                    <HelpCircle size={19} />
                    Help & Support
                </button>

                <button
                    type="button"
                    onClick={onClose}
                    className="w-full flex items-center gap-3 px-3 py-3 text-sm font-medium text-slate-500 hover:bg-slate-50 hover:text-slate-800 rounded-xl"
                >
                    <Settings size={19} />
                    Settings
                </button>

                <div className="border-t border-slate-100 pt-4 px-3">
                    <p className="text-xs font-bold text-slate-500">
                        VisualFind
                    </p>
                    <p className="text-[11px] text-slate-400 mt-1">
                        AI-powered product discovery
                    </p>
                </div>
            </div>
        </>
    );

    return (
        <>
            {/* Desktop sidebar */}
            <aside className="hidden lg:flex w-64 shrink-0 min-h-[calc(100vh-80px)] bg-white/80 border-r border-slate-200/80 flex-col justify-between p-5">
                {sidebarContent}
            </aside>

            {/* Mobile backdrop */}
            {mobileOpen && (
                <div
                    className="vf-mobile-overlay fixed inset-0 z-[60] bg-slate-950/40 backdrop-blur-[2px] lg:hidden"
                    onClick={onClose}
                    aria-hidden="true"
                />
            )}

            {/* Mobile drawer */}
            <aside
                className={`vf-mobile-drawer fixed top-0 left-0 z-[70] h-full w-[min(18rem,85vw)] bg-white shadow-2xl p-5 flex flex-col justify-between lg:hidden ${mobileOpen ? "translate-x-0" : "-translate-x-full"
                    }`}
                style={{
                    transform: mobileOpen ? "translateX(0)" : "translateX(-110%)",
                    visibility: mobileOpen ? "visible" : "hidden",
                }}
            >
                <div className="flex items-center justify-between mb-8">
                    <div className="flex items-center gap-2">
                        <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-indigo-600 to-violet-500 text-white flex items-center justify-center">
                            <ScanSearch size={19} />
                        </div>
                        <span className="font-extrabold text-slate-900">
                            VisualFind
                        </span>
                    </div>

                    <button
                        type="button"
                        onClick={onClose}
                        aria-label="Close navigation menu"
                        className="w-9 h-9 flex items-center justify-center rounded-xl text-slate-500 hover:bg-slate-100"
                    >
                        <X size={20} />
                    </button>
                </div>

                {sidebarContent}
            </aside>
        </>
    );
}

export default Sidebar;
