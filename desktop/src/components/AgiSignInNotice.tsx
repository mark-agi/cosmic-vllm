import "./agi-signin-notice.css";

export function AgiSignInNotice({ zh }: { zh: boolean }) {
  return (
    <small className="agi-signin-notice">
      {zh ? (
        <>
          登录即表示同意
          <a
            href="https://cosmicagi.cn/terms"
            target="_blank"
            rel="noopener noreferrer"
          >
            《服务协议》
          </a>
          ，并已阅读
          <a
            href="https://cosmicagi.cn/privacy"
            target="_blank"
            rel="noopener noreferrer"
          >
            《隐私政策》
          </a>
        </>
      ) : (
        <>
          By signing in, you agree to the{" "}
          <a
            href="https://cosmicagi.cn/terms"
            target="_blank"
            rel="noopener noreferrer"
          >
            Terms of Service
          </a>{" "}
          and acknowledge the{" "}
          <a
            href="https://cosmicagi.cn/privacy"
            target="_blank"
            rel="noopener noreferrer"
          >
            Privacy Policy
          </a>
          .
        </>
      )}
    </small>
  );
}
