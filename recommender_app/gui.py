from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from recommender_app.config import AppConfig
from recommender_app.model import KNNRecommender, build_accuracy_plot, evaluate_model, split_train_test
from recommender_app.reporting import generate_report
from recommender_app.storage import PurchaseRecord, load_purchases, save_purchases


class RecommenderApp(tk.Tk):
    def __init__(self, config: AppConfig, logger) -> None:
        super().__init__()
        self.config_data = config
        self.logger = logger

        self.title(f"{config.app_name} v{config.version}")
        self.geometry("980x700")
        self.configure(bg=config.theme_bg)

        self.purchases: list[PurchaseRecord] = []
        self.model = KNNRecommender()
        self.last_precision = 0.0
        self.last_recall = 0.0
        self.last_chart_path = "../output/accuracy.png"
        self.last_recommendations: list[tuple[str, float]] = []

        self._build_ui()
        self._load_default_data()

    def _build_ui(self) -> None:
        header = tk.Label(
            self,
            text="Рекомендаційна система для інтернет-магазину",
            bg=self.config_data.theme_bg,
            fg=self.config_data.theme_accent,
            font=("TkDefaultFont", 14, "bold"),
        )
        header.pack(pady=10)

        hint = tk.Label(
            self,
            text="Порада: спочатку додайте/завантажте покупки, потім натисніть 'Навчити модель'.",
            bg=self.config_data.theme_bg,
        )
        hint.pack(pady=(0, 10))

        notebook = ttk.Notebook(self)
        notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.data_tab = ttk.Frame(notebook)
        self.model_tab = ttk.Frame(notebook)
        self.rec_tab = ttk.Frame(notebook)

        notebook.add(self.data_tab, text="Дані")
        notebook.add(self.model_tab, text="Модель")
        notebook.add(self.rec_tab, text="Рекомендації")

        self._build_data_tab()
        self._build_model_tab()
        self._build_rec_tab()

    def _build_data_tab(self) -> None:
        form = ttk.LabelFrame(self.data_tab, text="Введення покупки")
        form.pack(fill=tk.X, padx=10, pady=10)

        ttk.Label(form, text="User ID:").grid(row=0, column=0, padx=6, pady=6, sticky="w")
        ttk.Label(form, text="Item ID:").grid(row=0, column=2, padx=6, pady=6, sticky="w")
        ttk.Label(form, text="Кількість:").grid(row=0, column=4, padx=6, pady=6, sticky="w")

        self.user_entry = ttk.Entry(form, width=18)
        self.item_entry = ttk.Entry(form, width=18)
        self.qty_entry = ttk.Entry(form, width=10)

        self.user_entry.grid(row=0, column=1, padx=6, pady=6)
        self.item_entry.grid(row=0, column=3, padx=6, pady=6)
        self.qty_entry.grid(row=0, column=5, padx=6, pady=6)

        ttk.Button(form, text="Додати", command=self.add_purchase).grid(row=0, column=6, padx=6, pady=6)

        actions = ttk.Frame(self.data_tab)
        actions.pack(fill=tk.X, padx=10, pady=(0, 10))

        ttk.Button(actions, text="Завантажити CSV", command=self.load_csv).pack(side=tk.LEFT, padx=5)
        ttk.Button(actions, text="Зберегти CSV", command=self.save_csv).pack(side=tk.LEFT, padx=5)
        ttk.Button(actions, text="Очистити дані", command=self.clear_data).pack(side=tk.LEFT, padx=5)

        columns = ("user", "item", "qty")
        self.table = ttk.Treeview(self.data_tab, columns=columns, show="headings", height=18)
        self.table.heading("user", text="User ID")
        self.table.heading("item", text="Item ID")
        self.table.heading("qty", text="Кількість")
        self.table.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

    def _build_model_tab(self) -> None:
        panel = ttk.LabelFrame(self.model_tab, text="Навчання і оцінка")
        panel.pack(fill=tk.X, padx=10, pady=10)

        ttk.Label(panel, text="Test ratio (0.1 - 0.5):").grid(row=0, column=0, padx=6, pady=6, sticky="w")
        ttk.Label(panel, text="Top-N:").grid(row=0, column=2, padx=6, pady=6, sticky="w")
        ttk.Label(panel, text="Neighbors K:").grid(row=0, column=4, padx=6, pady=6, sticky="w")

        self.test_ratio_entry = ttk.Entry(panel, width=10)
        self.test_ratio_entry.insert(0, "0.3")
        self.top_n_entry = ttk.Entry(panel, width=8)
        self.top_n_entry.insert(0, "5")
        self.k_entry = ttk.Entry(panel, width=8)
        self.k_entry.insert(0, "3")

        self.test_ratio_entry.grid(row=0, column=1, padx=6, pady=6)
        self.top_n_entry.grid(row=0, column=3, padx=6, pady=6)
        self.k_entry.grid(row=0, column=5, padx=6, pady=6)

        ttk.Button(panel, text="Навчити модель", command=self.train_model).grid(row=0, column=6, padx=8, pady=6)
        ttk.Button(panel, text="Побудувати графік", command=self.plot_accuracy).grid(row=0, column=7, padx=8, pady=6)

        self.metrics_label = ttk.Label(self.model_tab, text="Метрики: ще не обчислено")
        self.metrics_label.pack(anchor="w", padx=12, pady=8)

        self.chart_hint_label = ttk.Label(self.model_tab, text="Графік буде збережено у output/accuracy.png")
        self.chart_hint_label.pack(anchor="w", padx=12, pady=4)

    def _build_rec_tab(self) -> None:
        panel = ttk.LabelFrame(self.rec_tab, text="Персоналізовані рекомендації")
        panel.pack(fill=tk.X, padx=10, pady=10)

        ttk.Label(panel, text="User ID:").grid(row=0, column=0, padx=6, pady=6, sticky="w")
        self.rec_user_entry = ttk.Entry(panel, width=18)
        self.rec_user_entry.grid(row=0, column=1, padx=6, pady=6)

        ttk.Button(panel, text="Отримати рекомендації", command=self.make_recommendations).grid(
            row=0, column=2, padx=6, pady=6
        )
        ttk.Button(panel, text="Зберегти звіт", command=self.save_report).grid(row=0, column=3, padx=6, pady=6)

        self.recommendations_box = tk.Listbox(self.rec_tab, height=18)
        self.recommendations_box.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

    def _load_default_data(self) -> None:
        try:
            rows = load_purchases(self.config_data.default_data_file, self.logger)
            self.purchases = rows
            self.refresh_table()
            if rows:
                self.logger.info("Loaded %s purchase rows from default file", len(rows))
        except Exception as err:
            self.logger.exception("Failed to load default data: %s", err)

    def refresh_table(self) -> None:
        self.table.delete(*self.table.get_children())
        for row in self.purchases:
            self.table.insert("", tk.END, values=(row.user_id, row.item_id, row.quantity))

    def add_purchase(self) -> None:
        user_id = self.user_entry.get().strip()
        item_id = self.item_entry.get().strip()
        quantity_raw = self.qty_entry.get().strip()

        if not user_id or not item_id:
            messagebox.showerror("Помилка вводу", "User ID та Item ID не можуть бути порожніми.")
            return

        try:
            quantity = float(quantity_raw)
        except ValueError:
            messagebox.showerror("Помилка вводу", "Кількість повинна бути числом.")
            return

        if quantity <= 0:
            messagebox.showerror("Помилка вводу", "Кількість повинна бути більше 0.")
            return

        row = PurchaseRecord(user_id=user_id, item_id=item_id, quantity=quantity)
        self.purchases.append(row)
        self.refresh_table()
        self.logger.info("Added purchase row: user=%s item=%s qty=%s", user_id, item_id, quantity)

        self.user_entry.delete(0, tk.END)
        self.item_entry.delete(0, tk.END)
        self.qty_entry.delete(0, tk.END)

    def load_csv(self) -> None:
        path = filedialog.askopenfilename(
            title="Оберіть CSV файл",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if not path:
            return

        try:
            self.purchases = load_purchases(path, self.logger)
            self.refresh_table()
            messagebox.showinfo("Успіх", f"Завантажено записів: {len(self.purchases)}")
            self.logger.info("Loaded CSV from %s with %s rows", path, len(self.purchases))
        except Exception as err:
            self.logger.exception("CSV load error: %s", err)
            messagebox.showerror("Помилка", "Не вдалося завантажити CSV. Деталі у log-файлі.")

    def save_csv(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Зберегти CSV",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")],
            initialfile="purchases.csv",
        )
        if not path:
            return

        try:
            save_purchases(path, self.purchases)
            self.logger.info("Saved CSV to %s", path)
            messagebox.showinfo("Успіх", "Дані успішно збережено.")
        except Exception as err:
            self.logger.exception("CSV save error: %s", err)
            messagebox.showerror("Помилка", "Не вдалося зберегти файл. Деталі у log-файлі.")

    def clear_data(self) -> None:
        if messagebox.askyesno("Підтвердження", "Очистити всі записи покупок?"):
            self.purchases.clear()
            self.refresh_table()
            self.logger.info("Purchase dataset cleared")

    def _read_model_params(self) -> tuple[float, int, int]:
        try:
            test_ratio = float(self.test_ratio_entry.get().strip())
            top_n = int(self.top_n_entry.get().strip())
            k = int(self.k_entry.get().strip())
        except ValueError as err:
            raise ValueError("Параметри моделі повинні бути числами.") from err

        if not 0.1 <= test_ratio <= 0.5:
            raise ValueError("Test ratio повинен бути в діапазоні 0.1 - 0.5")
        if top_n <= 0 or k <= 0:
            raise ValueError("Top-N та K повинні бути > 0")

        return test_ratio, top_n, k

    def train_model(self) -> None:
        if len(self.purchases) < 3:
            messagebox.showwarning("Недостатньо даних", "Для навчання потрібно мінімум 3 записи.")
            return

        try:
            test_ratio, top_n, k = self._read_model_params()
            train, test = split_train_test(self.purchases, test_ratio=test_ratio, seed=42)
            metrics = evaluate_model(train, test, top_n=top_n, neighbors_k=k)

            self.model.fit(self.purchases)
            self.last_precision = metrics.precision_at_k
            self.last_recall = metrics.recall_at_k

            self.metrics_label.config(
                text=f"Метрики: Precision@K={metrics.precision_at_k:.3f}, Recall@K={metrics.recall_at_k:.3f}"
            )
            self.logger.info(
                "Model evaluated on train/test and fitted on full dataset. rows=%s train=%s test=%s precision=%.3f recall=%.3f",
                len(self.purchases),
                len(train),
                len(test),
                metrics.precision_at_k,
                metrics.recall_at_k,
            )
        except Exception as err:
            self.logger.exception("Training error: %s", err)
            messagebox.showerror("Помилка", str(err))

    def plot_accuracy(self) -> None:
        if len(self.purchases) < 3:
            messagebox.showwarning("Недостатньо даних", "Для побудови графіка потрібно мінімум 3 записи.")
            return

        try:
            test_ratio, top_n, _ = self._read_model_params()
            output = "output/accuracy.png"
            metrics = build_accuracy_plot(
                self.purchases,
                test_ratio=test_ratio,
                seed=42,
                top_n=top_n,
                k_values=[1, 2, 3, 4, 5, 6],
                output_path=output,
            )

            self.last_chart_path = output
            self.chart_hint_label.config(text=f"Графік збережено: {output}")
            self.logger.info("Accuracy chart created at %s. Metrics: %s", output, metrics)
            messagebox.showinfo("Успіх", f"Графік збережено у {output}")
        except Exception as err:
            self.logger.exception("Plot error: %s", err)
            messagebox.showerror("Помилка", str(err))

    def make_recommendations(self) -> None:
        user_id = self.rec_user_entry.get().strip()
        if not user_id:
            messagebox.showerror("Помилка вводу", "Вкажіть User ID")
            return

        if self.model.matrix is None:
            messagebox.showwarning("Модель не навчена", "Спочатку натисніть 'Навчити модель'.")
            return

        try:
            top_n = int(self.top_n_entry.get().strip())
            k = int(self.k_entry.get().strip())
            recs = self.model.recommend(user_id, top_n=top_n, neighbors_k=k)
            self.last_recommendations = recs

            self.recommendations_box.delete(0, tk.END)
            if not recs:
                self.recommendations_box.insert(tk.END, "Немає доступних рекомендацій")
            else:
                for idx, (item_id, score) in enumerate(recs, start=1):
                    self.recommendations_box.insert(tk.END, f"{idx}. {item_id} (score={score:.3f})")

            self.logger.info("Recommendations generated for user=%s: %s", user_id, recs)
        except Exception as err:
            self.logger.exception("Recommendation error: %s", err)
            messagebox.showerror("Помилка", "Не вдалося сформувати рекомендації. Деталі у log-файлі.")

    def save_report(self) -> None:
        user_id = self.rec_user_entry.get().strip() or "unknown"
        path = filedialog.asksaveasfilename(
            title="Зберегти звіт",
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt")],
            initialfile="report.txt",
        )
        if not path:
            return

        try:
            users_count = len({p.user_id for p in self.purchases})
            items_count = len({p.item_id for p in self.purchases})

            generate_report(
                report_path=path,
                app_version=self.config_data.version,
                purchases_count=len(self.purchases),
                users_count=users_count,
                items_count=items_count,
                precision=self.last_precision,
                recall=self.last_recall,
                recommendations=self.last_recommendations,
                chart_path=self.last_chart_path,
            )
            self.logger.info("Report saved for user=%s to %s", user_id, path)
            messagebox.showinfo("Успіх", "Звіт сформовано та збережено.")
        except Exception as err:
            self.logger.exception("Report save error: %s", err)
            messagebox.showerror("Помилка", "Не вдалося сформувати звіт. Деталі у log-файлі.")
