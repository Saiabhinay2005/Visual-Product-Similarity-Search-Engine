
import { useEffect, useState } from "react";
import { BrowserRouter, Routes, Route } from "react-router-dom";

import Navbar from "./components/Navbar";
import dashboardStyles from "./dashboard.css?inline";
import ProtectedRoute from "./components/ProtectedRoute";

import Home from "./pages/Home";
import ModelComparison from "./pages/ModelComparison";
import About from "./pages/About";
import Register from "./pages/Register";
import Login from "./pages/Login";
import ForgotPassword from "./pages/ForgotPassword";
import ResetPassword from "./pages/ResetPassword";

import { AuthProvider, useAuth } from "./context/AuthContext";
import api from "./api/axios";

function DashboardLayout() {
  const [page, setPage] = useState("Search");
  const [options, setOptions] = useState(null);
  const [optionsError, setOptionsError] = useState("");
  const { setUser } = useAuth();

  useEffect(() => {
    const controller = new AbortController();
    api.get("/api/search-options", { signal: controller.signal })
      .then(({ data }) => setOptions(data))
      .catch(err => {
        if (controller.signal.aborted) return;
        if (err.response?.status === 401) return setUser(null);
        setOptionsError("Could not load filters. Refresh to try again.");
      });
    return () => controller.abort();
  }, [setUser]);

  return (
    <>
      <style>{dashboardStyles}</style>
      <Navbar page={page} onNavigate={setPage} />
      <main id="search-page" className="page" hidden={page !== "Search"}>
        <Home options={options} optionsError={optionsError} />
      </main>
      {page === "Model Comparison" && (
        <ModelComparison comparison={options?.comparison} loading={!options && !optionsError} />
      )}
      {page === "About" && <About />}
      <footer>
        <p>Visual Product Similarity Search Engine</p>
        <small>Powered by ResNet50, CLIP and FAISS</small>
      </footer>
    </>
  );
}

function App() {
  return (
    <AuthProvider>
      <BrowserRouter>
        <Routes>
          <Route path="/register" element={<Register />} />
          <Route path="/login" element={<Login />} />
          <Route path="/forgot-password" element={<ForgotPassword />} />
          <Route path="/reset-password" element={<ResetPassword />} />

          <Route element={<ProtectedRoute />}>
            <Route path="/" element={<DashboardLayout />} />
          </Route>
        </Routes>
      </BrowserRouter>
    </AuthProvider>
  );
}

export default App;
