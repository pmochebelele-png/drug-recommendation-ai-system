function Sidebar({ activePage, setActivePage }) {
  const menuItems = [
    {
      id: "predict",
      icon: "PR",
      label: "Predict & Recommend",
      description: "Check symptoms and get suggestions",
    },
    {
      id: "drug",
      icon: "DA",
      label: "Drug Analysis",
      description: "View simple drug results",
    },
    {
      id: "condition",
      icon: "CA",
      label: "Condition Analysis",
      description: "Compare drugs by condition",
    },
    {
      id: "rating",
      icon: "FB",
      label: "Feedback",
      description: "Add a rating and short review",
    },
  ];

  return (
    <aside className="sidebar">
      <div className="sidebar-panel">
        <div className="brand-block">
          <div className="brand-mark">DR</div>
          <h2>DrugReco</h2>
        </div>

        <nav className="sidebar-nav">
          {menuItems.map((item, index) => (
            <button
              key={item.id}
              className={activePage === item.id ? "active" : ""}
              onClick={() => setActivePage(item.id)}
            >
              <span className="nav-icon">{item.icon}</span>
              <span className="nav-copy">
                <span className="nav-title">{item.label}</span>
                <span className="nav-desc">{item.description}</span>
              </span>
              <span className="nav-index">0{index + 1}</span>
            </button>
          ))}
        </nav>
      </div>
    </aside>
  );
}

export default Sidebar;
