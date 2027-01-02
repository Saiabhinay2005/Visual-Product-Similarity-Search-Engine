
import { useEffect, useRef, useState } from "react";
import { LogOut, ChevronDown } from "lucide-react";

import { useNavigate } from "react-router-dom";
import { useAuth } from "../context/AuthContext";

function Navbar({ page, onNavigate }) {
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

    const navigatePage = name => {
        onNavigate(name);
        window.scrollTo(0, 0);
    };

    return (
        <header className="navbar">
            <a className="brand" href="/" onClick={event => {
                event.preventDefault();
                navigatePage("Search");
            }}>Visual Product Similarity Search</a>
            <nav className="navigation">
                {["Search", "Model Comparison", "About"].map(name => (
                    <button key={name} type="button" className={page === name ? "nav-link active" : "nav-link"}
                        aria-current={page === name ? "page" : undefined} onClick={() => navigatePage(name)}>
                        {name}
                    </button>
                ))}
            </nav>
            <div className="profile" ref={dropdownRef}>
                <button type="button" onClick={() => setProfileOpen(current => !current)}
                    aria-expanded={profileOpen} aria-label="Open profile menu">
                    <span>{user?.full_name || "User"}</span>
                    <strong>{initials}</strong>
                    <ChevronDown size={15} />
                </button>
                {profileOpen && (
                    <div className="profile-dropdown">
                        <strong>{user?.full_name || "User"}</strong>
                        <small>{user?.email}</small>
                        <button type="button" className="secondary-button" onClick={handleLogout} disabled={loggingOut}>
                            <LogOut size={16} /> {loggingOut ? "Logging out..." : "Log out"}
                        </button>
                    </div>
                )}
            </div>
        </header>
    );
}

export default Navbar;
