
import {
    createContext,
    useContext,
    useState,
    useEffect,
    useCallback,
} from "react";

import api from "../api/axios";

const AuthContext = createContext(null);

export function AuthProvider({ children }) {
    const [user, setUser] = useState(null);
    const [authLoading, setAuthLoading] = useState(true);

    const refreshUser = useCallback(async () => {
        try {
            const response = await api.get("/api/auth/me");

            // Supports either { user: {...} } or a direct user object.
            const currentUser = response.data?.user ?? response.data;

            setUser(currentUser);
            return currentUser;
        } catch {
            setUser(null);
            return null;
        }
    }, []);

    useEffect(() => {
        const checkSession = async () => {
            await refreshUser();
            setAuthLoading(false);
        };

        checkSession();
    }, [refreshUser]);

    const logout = async () => {
        try {
            await api.post("/api/auth/logout");
        } finally {
            setUser(null);
        }
    };

    return (
        <AuthContext.Provider
            value={{
                user,
                setUser,
                authLoading,
                refreshUser,
                logout,
            }}
        >
            {children}
        </AuthContext.Provider>
    );
}

export function useAuth() {
    const context = useContext(AuthContext);

    if (!context) {
        throw new Error("useAuth must be used inside AuthProvider");
    }

    return context;
}
